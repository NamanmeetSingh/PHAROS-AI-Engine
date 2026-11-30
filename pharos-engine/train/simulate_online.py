"""Does learning from the user's answers help, and do the safeguards matter?  Prequential ("test, then train") evaluation on a stream of calls.

For each fold i of a grouped 5-fold split (by scam-story family):
    base model  : trained on 3 folds (not i, not i+1)             -> the offline model at deployment time
    stream      : the dialogues of fold i, in random order, one 'call' at a time (stories the base model never saw)
    retention   : fold i+1 (also unseen), scored before and after the stream: has learning damaged what the model knew?
For every call of the stream:  (1) predict with the CURRENT weights and run the shipped fusion -> this is the outcome that counts;
                               (2) then the user answers (optionally wrongly, with probability `noise`) and the variant learns from it.
Variants:  frozen | kb_only (the retrieval memory grows, weights fixed: what the engine did before) | weights (pharos/online.py) | kb+weights
           and ablations of the safeguards under label noise: no replay, no L2-SP pull, no trust region, no validation gate.
Metrics (stream, all calls / second half): benign calls that ended WARN or SCAM, benign calls that reached SCAM, scam calls that reached SCAM, scam calls flagged at all.
Retention (fold i+1, window level): AUC, false-positive rate and recall at 0.5, before and after.
    python train/simulate_online.py [--noise 0 0.2] [--folds 0 1 2 3 4] [--jobs 5] [--out cache/online_sim.json]
Hyper-parameters (lam, replay ratio, kappa) were chosen on fold 0 only; the table reports folds 1-4 (use --folds to see all)."""
import argparse, copy, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import train_intent as T
from pharos.fusion import Fusion, FusionParams
from pharos.intent import IntentModel
from pharos.online import OnlineConfig, OnlineLearner, ReplayMemory, TfidfMember, scrub


def load():
    D = [json.loads(l) for l in open(os.path.join(HERE, "..", "data-v2", "dialogues.jsonl"), encoding="utf-8-sig")]
    D = [d for d in D if not str(d.get("note", "")).startswith("mirrors")]
    D += [json.loads(l) for l in open(os.path.join(HERE, "..", "data-v2", "asr_roundtrip.jsonl"), encoding="utf-8-sig")]
    keep = {d["id"] for d in D if "asr_stream" not in d}
    return [d for d in D if "asr_stream" not in d or d["id"].split("__asr_")[0] in keep]


def build(ds):
    return [s for d in ds for v in ("split", "mixed") for s in T.samples(d, v) + T.samples(d, v, noise=0.08, seed=1)]


def call_outcome(model, d, params):
    rows = T.samples(d, "split")
    p2, p3, pi = model.predict([r["x"] for r in rows])
    for r, a, b, c in zip(rows, p2, p3, pi): r.update(p2=a, p3=b, pi=c)
    fw, fs = T.run_fusion(rows, params)
    return rows, p2, fw, fs


def retention(model, test_rows):
    p2 = model.predict([r["x"] for r in test_rows])[0]; y = np.array([r["risk"] >= 2 for r in test_rows])
    return dict(auc=float(roc_auc_score(y, p2)), fpr=float((p2[~y] >= 0.5).mean()), tpr=float((p2[y] >= 0.5).mean()))


VARIANTS = {   # name: (kb grows, weights learn, OnlineConfig overrides); "res" in the overrides = add the hashed online block to the base model first
    "frozen": (False, False, {}),
    "kb_only": (True, False, {}),
    "weights": (False, True, {}),
    "kb+weights": (True, True, {}),
    "weights + hashed block": (False, True, dict(res=True)),
    "kb+weights + hashed block": (True, True, dict(res=True)),
    "kb+weights, no replay": (True, True, dict(replay_ratio=0.0)),
    "kb+weights, no L2-SP": (True, True, dict(lam=1e-4)),
    "kb+weights, no trust region": (True, True, dict(kappa=1e9, bias_max=1e9)),
    "kb+weights, no gate": (True, True, dict(gate=False)),
    "kb+weights, no safeguards": (True, True, dict(replay_ratio=0.0, lam=1e-4, kappa=1e9, bias_max=1e9, gate=False)),
}


def run_fold(args):
    fold, noise, names, cfg_over, seed = args
    D = load(); fam = np.array([d["family"] for d in D]); ids = [d["id"] for d in D]
    parts = [te for _, te in GroupKFold(5).split(ids, groups=fam)]
    stream_i, test_i = parts[fold], parts[(fold + 1) % 5]
    train_i = [i for j, p in enumerate(parts) if j not in (fold, (fold + 1) % 5) for i in p]
    t0 = time.time()
    R = build([D[i] for i in train_i])
    base = IntentModel().fit([r["x"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
    mem = ReplayMemory.from_rows(R, keep=4000, seed=seed)
    params = FusionParams(**json.load(open(os.path.join(HERE, "..", "cache", "fusion_params.json")))) if os.path.exists(os.path.join(HERE, "..", "cache", "fusion_params.json")) else FusionParams(
        ema=0.6, peak_w=3, t_warn=0.5, t_scam=0.9, need_intents=3, comp_thr=0.7)
    test_rows = [s for i in test_i for s in T.samples(D[i], "split")]
    ret0 = retention(base, test_rows)
    order = list(stream_i); random.Random(seed + fold).shuffle(order)
    out = {}
    for name in names:
        kb_on, w_on, over = VARIANTS[name]; over = dict(over); res = over.pop("res", False)
        m = copy.deepcopy(base); rng = random.Random(seed * 100 + fold)
        if res: m.add_residual()
        L = OnlineLearner([TfidfMember(m)], copy.deepcopy(mem), OnlineConfig(**{**cfg_over, **over})) if w_on else None
        res = []
        for n, i in enumerate(order):
            d = D[i]
            rows, p2, fw, fs = call_outcome(m, d, params)
            y = np.array([r["risk"] >= 2 for r in rows]); pc = np.clip(p2, 1e-6, 1 - 1e-6)
            res.append(dict(label=d["label"], warn=fw is not None, scam=fs is not None, ll=float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).sum()), nw=len(y),
                            fpw=int(((p2 >= 0.5) & ~y).sum()), nneg=int((~y).sum())))
            if not (kb_on or w_on): continue
            label = "scam" if d["label"] == "scam" else "safe"
            if rng.random() < noise: label = "safe" if label == "scam" else "scam"            # a wrong answer
            wins = [(r["x"], r["x"], float(p)) for r, p in zip(rows, p2)]
            if kb_on:                                                                           # what Engine.learn() has always done
                top = sorted(wins, key=lambda w: -w[2])[:6]
                m.add_kb([scrub(t) for t, _, _ in top], [2 if label == "scam" else 0] * len(top), group=f"live:{d['id']}")
            if w_on: L.feedback(d["id"], label, wins)
        half = len(res) // 2
        def rate(rs, f, lab): sel = [r for r in rs if r["label"] == lab]; return (sum(f(r) for r in sel), len(sel))
        summ = {}
        for part, rs in (("all", res), ("2nd half", res[half:])):
            summ[part] = dict(benign_alert=rate(rs, lambda r: r["warn"] or r["scam"], "benign"), benign_scam=rate(rs, lambda r: r["scam"], "benign"),
                              scam_scam=rate(rs, lambda r: r["scam"], "scam"), scam_flag=rate(rs, lambda r: r["warn"] or r["scam"], "scam"),
                              wll=(sum(r["ll"] for r in rs), sum(r["nw"] for r in rs)), wfp=(sum(r["fpw"] for r in rs), sum(r["nneg"] for r in rs)))
        summ["retention"] = dict(before=ret0, after=retention(m, test_rows))
        if L: summ["status"] = {k: v for k, v in L.status().items() if k != "drift"}; summ["max_drift"] = max(L.status()["drift"].values() or [0])
        out[name] = summ
        print(f"  fold {fold} noise {noise} {name:30s} done ({time.time() - t0:.0f}s)", flush=True)
    return fold, noise, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", nargs="*", type=float, default=[0.0, 0.2])
    ap.add_argument("--folds", nargs="*", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--lam", type=float, default=None); ap.add_argument("--replay", type=float, default=None); ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "cache", "online_sim.json"))
    a = ap.parse_args()
    over = {k: v for k, v in dict(lam=a.lam, replay_ratio=a.replay, kappa=a.kappa).items() if v is not None}
    jobs = []
    for noise in a.noise:
        names = a.variants or (["frozen", "kb_only", "weights", "kb+weights"] if noise == 0 else list(VARIANTS))
        jobs += [(f, noise, names, over, a.seed) for f in a.folds]
    t = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex: results = list(ex.map(run_fold, jobs))
    json.dump([dict(fold=f, noise=n, res=r) for f, n, r in results], open(a.out, "w"), indent=1)
    for noise in a.noise:
        rs = [r for f, n, r in results if n == noise]
        print(f"\n=== label noise {noise:.0%}   folds {sorted(f for f, n, _ in results if n == noise)}   ({sum(len(r) for r in rs) and len(rs)} streams, {time.time() - t:.0f}s)")
        print(f"{'variant':32s} {'benign alerted':>16s} {'benign->SCAM':>13s} {'scam->SCAM':>12s} {'scam flagged':>13s} | {'window logloss':>14s} {'window FPR':>11s} | {'2nd half: benign alert':>22s} {'logloss':>8s} | retention AUC / FPR / TPR (before -> after)")
        for name in rs[0]:
            agg = lambda part, key: tuple(sum(r[name][part][key][k] for r in rs) for k in (0, 1))
            fmt = lambda t: f"{int(t[0])}/{int(t[1])} ({100 * t[0] / max(1, t[1]):.0f}%)"
            ll = lambda part: agg(part, "wll")[0] / max(1, agg(part, "wll")[1])
            fp = lambda t: f"{100 * t[0] / max(1, t[1]):.1f}%"
            ret = lambda w, k: np.mean([r[name]["retention"][w][k] for r in rs])
            print(f"{name:32s} {fmt(agg('all', 'benign_alert')):>16s} {fmt(agg('all', 'benign_scam')):>13s} {fmt(agg('all', 'scam_scam')):>12s} {fmt(agg('all', 'scam_flag')):>13s} | "
                  f"{ll('all'):14.4f} {fp(agg('all', 'wfp')):>11s} | {fmt(agg('2nd half', 'benign_alert')):>22s} {ll('2nd half'):8.4f} | "
                  f"{ret('before', 'auc'):.3f}->{ret('after', 'auc'):.3f} / {ret('before', 'fpr'):.3f}->{ret('after', 'fpr'):.3f} / {ret('before', 'tpr'):.3f}->{ret('after', 'tpr'):.3f}")


if __name__ == "__main__":
    main()
