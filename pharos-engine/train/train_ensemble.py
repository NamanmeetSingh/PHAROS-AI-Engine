"""Stack the members of the intent committee and test whether the committee earns its place.
    python train/train_ensemble.py --oof tfidf=cache/oof_tfidf.pkl dense=cache/oof_dense.pkl muril=cache/oof_muril.pkl
            [--save models/ensemble --final-tfidf models/intent.joblib --final-dense models/dense.joblib --final-transformer muril=models/muril]
Every member must have been cross-validated on the SAME grouped folds (train_intent.py --dump-oof, oof_dense.py --oof, train_transformer_intent.py --oof), so each row of an
out-of-fold file is a prediction from a model that never saw that call's story family.
1. align the members' predictions window by window;
2. fit the meta-learner (per-output logistic regression on the members' logits + their spread) with grouped cross-validation of its own, so its predictions are out-of-fold too;
3. compare, on the same cost function and with fusion parameters tuned separately for each system:  every member alone | equal-weight average of logits | the stack | the stack without the
   disagreement input | the stack minus each member (ablation). Window level: AUC, precision, recall. Call level: scam flagged, alert before the victim complied, benign warned / reaching SCAM;
4. with --save: fit the meta-learner on all out-of-fold rows, tune fusion for it, and write the ensemble directory the engine loads (PHAROS_ENSEMBLE).
A member that does not help gets a small stacker weight and shows no gain in the ablation: report it as such rather than keeping it for show."""
import argparse, itertools, os, pickle, sys
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import train_intent as T
from pharos.ensemble import IntentEnsemble, Member, Stacker, logit
from pharos.fusion import FusionParams
from pharos.online import HEADS

VIEWS = [f"{v}/{c}" for v in ("split", "mixed") for c in ("clean", "noisy")]


def load_oof(path):
    slim, meta = pickle.load(open(path, "rb")); return slim, meta


def align(oofs):
    """-> keys [(dialogue id, 'view/cond', k, f)], P (n, 9, M), Y (n, 9), comp (n,), risk (n,)"""
    names = list(oofs); ref = oofs[names[0]][0]
    idx = [{(key, r["k"], r["f"]): r for key, rs in slim.items() for r in rs} for slim, _ in oofs.values()]
    common = [k for k in idx[0] if all(k in i for i in idx[1:])]
    common.sort(key=lambda k: (k[0][0], k[0][1], k[1], k[2]))
    n = len(common); P = np.zeros((n, len(HEADS), len(names))); Y = np.zeros((n, len(HEADS))); comp = np.zeros(n); risk = np.zeros(n, int)
    for j, i in enumerate(idx):
        for a, k in enumerate(common):
            r = i[k]; P[a, :, j] = np.r_[r["p2"], r["p3"], r["pi"]]
            if j == 0: Y[a] = np.r_[float(r["risk"] >= 2), float(r["risk"] >= 3), [float(v) for v in r["ints"]]]; comp[a] = r["comp"]; risk[a] = r["risk"]
    return common, P, Y, comp, risk, oofs[names[0]][1]


def to_oof(common, S, comp, risk):
    """probabilities (n, 9) -> the {(id, 'view/cond'): rows} structure of train_intent.evaluate"""
    out = {}
    for (key, k, f), p, c, rk in zip(common, S, comp, risk):
        out.setdefault(key, []).append(dict(k=k, f=f, comp=c, risk=rk, p2=p[0], p3=p[1], pi=p[2:]))
    return out


AXES = [(0.4, 0.6), (3, 5), (0.5, 0.6, 0.7), (0.7, 0.8, 0.9), (2, 3), (0.5, 0.7)]
NAMES = ("ema", "peak_w", "t_warn", "t_scam", "need_intents", "comp_thr")


def tune(oof, byid, fast=False):
    axes = [(a[0], a[-1]) if fast and len(a) > 2 else a for a in AXES]
    mk = lambda c: FusionParams(**{n: ax[i] for n, ax, i in zip(NAMES, axes, c)})
    slices = [("written", lambda d: "asr_stream" not in d), ("asr", lambda d: "asr_stream" in d)]
    def cost(P):
        tot = 0
        for _, fn in slices:
            for v in VIEWS:
                r = T.evaluate(oof, byid, v, P, fn); tot += r["benign_scam"] * 3 + r["benign_warn"] + (r["scam_total"] - r["scam_flagged"]) * 4 + (r["comp_total"] - r["before"]) * 5
        return tot
    cells = list(itertools.product(*[range(len(a)) for a in axes])); raw = {c: cost(mk(c)) for c in cells}
    nb = lambda c: [c] + [c[:i] + (c[i] + d,) + c[i + 1:] for i in range(len(c)) for d in (-1, 1) if 0 <= c[i] + d < len(axes[i])]
    return mk(min(cells, key=lambda c: (np.mean([raw[n] for n in nb(c)]), raw[c])))


def summarize(name, S, Y, common, comp, risk, meta, byid, fast):
    y = Y[:, 0] >= 0.5; p = S[:, 0]
    pr, rc, f1, _ = precision_recall_fscore_support(y, p >= 0.5, average="binary")
    oof = to_oof(common, S, comp, risk); best = tune(oof, byid, fast)
    asr = lambda d: "asr_stream" in d
    r = T.evaluate(oof, byid, "split/clean", best, asr)
    w = T.evaluate(oof, byid, "split/clean", best, lambda d: "asr_stream" not in d)
    print(f"{name:34s} AUC {roc_auc_score(y, p):.3f} P {pr:.2f} R {rc:.2f} | ASR-style: scam {r['scam_flagged']}/{r['scam_total']} before-compliance {r['before']}/{r['comp_total']} "
          f"benign warn {r['benign_warn']}/{r['benign_total']} SCAM {r['benign_scam']} | written: scam {w['scam_flagged']}/{w['scam_total']} benign warn {w['benign_warn']}/{w['benign_total']} SCAM {w['benign_scam']}", flush=True)
    return best


def stack_oof(P, Y, groups, use_unc=True, C=1.0):
    S = np.zeros((len(P), len(HEADS)))
    for tr, te in GroupKFold(5).split(P, groups=groups):
        st = Stacker(P.shape[2], use_unc).fit(P[tr], Y[tr], C); S[te] = st.predict(P[te])[0]
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True, help="name=path/to/oof.pkl for every member (the first is the reference)")
    ap.add_argument("--save"); ap.add_argument("--fast", action="store_true", help="coarser fusion grid")
    ap.add_argument("--final-tfidf"); ap.add_argument("--final-dense"); ap.add_argument("--final-transformer", nargs="*", default=[])
    a = ap.parse_args()
    oofs = {kv.split("=", 1)[0]: load_oof(kv.split("=", 1)[1]) for kv in a.oof}
    common, P, Y, comp, risk, meta = align(oofs)
    names = list(oofs); byid = meta
    groups = np.array([meta[k[0][0]]["family"] for k in common])
    print(f"{len(names)} members {names}; {len(common)} aligned windows, {len(set(groups))} families\n")
    best = {}
    for j, n in enumerate(names): best[n] = summarize(f"member: {n}", P[:, :, j], Y, common, comp, risk, meta, byid, a.fast)
    avg = 1 / (1 + np.exp(-logit(P).mean(2))); summarize("equal-weight average of logits", avg, Y, common, comp, risk, meta, byid, a.fast)
    S = stack_oof(P, Y, groups); best["stack"] = summarize("STACK (logits + spread)", S, Y, common, comp, risk, meta, byid, a.fast)
    summarize("stack without the spread input", stack_oof(P, Y, groups, use_unc=False), Y, common, comp, risk, meta, byid, a.fast)
    if len(names) > 2:
        for j, n in enumerate(names):
            keep = [i for i in range(len(names)) if i != j]
            summarize(f"stack minus {n}", stack_oof(P[:, :, keep], Y, groups), Y, common, comp, risk, meta, byid, a.fast)
    st = Stacker(len(names)).fit(P, Y)
    print("\nmeta-learner weights for P(risk>=2):", dict(zip(names + ["spread"], np.round(st.W[0], 2))), "bias", round(float(st.b[0]), 2))
    if a.save:
        import joblib
        members = []
        if a.final_tfidf:
            b = joblib.load(a.final_tfidf); members.append(Member("tfidf", b["model"], "tfidf")); replay = b.get("replay")
        for n in names:
            if n == "tfidf": continue
            if n == "dense" and a.final_dense: members.append(Member("dense", joblib.load(a.final_dense), "raw"))
            for kv in a.final_transformer:
                nm, path = kv.split("=", 1)
                if nm == n:
                    from pharos.transformer_intent import TransformerIntent
                    members.append(Member(n, TransformerIntent.load(path, "cpu"), "raw"))
        order = [m.name for m in members]
        if sorted(order) != sorted(names): print(f"WARNING: members with an OOF file but no final model: {sorted(set(names) - set(order))}; they are left out of the saved ensemble");
        keep = [names.index(n) for n in order]
        st = Stacker(len(order)).fit(P[:, :, keep], Y)                       # fit on all out-of-fold rows, in the order of the saved members
        ens = IntentEnsemble(members, st)
        ens.save(a.save, fusion=best["stack"].__dict__, replay=replay if a.final_tfidf else None)
        print("saved ensemble ->", a.save, "| fusion:", best["stack"])


if __name__ == "__main__":
    main()
