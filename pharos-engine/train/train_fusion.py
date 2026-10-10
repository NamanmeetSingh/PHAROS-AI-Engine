"""Phase 4 as a learned model: can a small sequence model over the per-window predictions beat the hand-tuned rolling fusion?

    python train_intent.py --no-mirrors --extra ../data-v2/asr_roundtrip.jsonl --dump-oof oof.pkl      # out-of-fold window predictions
    python train_fusion.py oof.pkl [--save ../models/fusion_learned.joblib]

Both fusions see the same out-of-fold predictions (windows scored by a model that never saw their story family). The learned one is trained and tested
grouped by family (5 folds over the dialogues' out-of-fold sequences), so it is judged on stories it has not seen either. Per update the features are the
rolling summaries a human would look at: this window's risk, its running average, the 3- and 5-window peaks, how many distinct tactics have been heard,
the victim-compliance cue, and how many windows the call has lasted. Output: P(a scam is under way), turned into safe/warn/scam with two thresholds, a latch and
the same compliance rule as the hand-tuned fusion."""
import argparse, itertools, os, pickle, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pharos.fusion import FusionParams

NI = 7


def features(rows):
    """rows: one dialogue's window predictions in order (dicts with p2, p3, pi, comp) -> (T, F) rolling features."""
    X, ema, hist, seen, comp_max = [], 0.0, [], np.zeros(NI), 0.0
    for t, r in enumerate(rows):
        p2, pi = float(r["p2"]), np.asarray(r["pi"], float)
        ema = 0.6 * ema + 0.4 * p2; hist.append(p2)
        seen = np.maximum(seen, pi); comp_max = max(comp_max, float(r["comp"]))
        X.append([p2, float(r["p3"]), ema, max(hist[-3:]), max(hist[-5:]), max(hist), float(np.mean(hist[-3:])), p2 - (hist[-2] if t else 0.0),
                  float((seen >= 0.5).sum()), float(seen.mean()), float(r["comp"]), comp_max, min(t, 30) / 30.0, *pi, *seen])
    return np.array(X)


def labels(rows, scam):
    """1 from the first window that contains a risky turn onwards (scam dialogues), 0 everywhere else."""
    return np.maximum.accumulate(np.array([r["risk"] >= 2 for r in rows])).astype(int) if scam else np.zeros(len(rows), int)


class Policy:
    """P(scam under way) per update -> level. warn at >= a (kept while P >= 0.7a), scam at >= b, scam latched, warn + compliance cue -> scam."""
    def __init__(self, a, b, comp_thr=0.5): self.a, self.b, self.comp_thr = a, b, comp_thr

    def run(self, P, comp):
        lvl, latched, out = "safe", False, []
        for p, c in zip(P, comp):
            if latched: new = "scam"
            elif p >= self.b or (lvl == "warn" and c >= self.comp_thr and p >= self.a): new = "scam"
            elif p >= self.a or (lvl == "warn" and p >= 0.7 * self.a): new = "warn"
            else: new = "safe"
            latched, lvl = latched or new == "scam", new
            out.append(new)
        return out


def make_oof_levels(oof, P, policy):
    """oof rows + learned P -> {(id, view): rows with 'lvl'} in the shape train_intent.evaluate expects (it re-runs a Fusion, so a stand-in is used there)."""
    return {k: [{**r, "lvl": l} for r, l in zip(rows, policy.run(P[k], [r["comp"] for r in rows]))] for k, rows in oof.items()}


def score(oof, meta, view, levels, only=None):
    """same metrics as train_intent.evaluate, from precomputed levels"""
    tp = fn = bw = bs = nb = before = tot = 0; lag = []
    for (i, v), rows in levels.items():
        if v != view: continue
        d = meta[i]
        if only and not only(d): continue
        fw = next((r["k"] for r in rows if r["lvl"] != "safe"), None); fs = next((r["k"] for r in rows if r["lvl"] == "scam"), None)
        if d["label"] == "scam":
            if fs is not None or fw is not None: tp += 1; lag.append((fs if fs is not None else fw) - d["first_risk_turn"])
            else: fn += 1
            if d["compromise_turn"] is not None: tot += 1; before += (fs is not None and fs < d["compromise_turn"]) or (fw is not None and fw < d["compromise_turn"])
        else: nb += 1; bw += fw is not None; bs += fs is not None
    return dict(scam_flagged=tp, scam_total=tp + fn, benign_warn=bw, benign_scam=bs, benign_total=nb, before=before, comp_total=tot, lag=float(np.median(lag)) if lag else float("nan"))


def cost(r): return r["benign_scam"] * 3 + r["benign_warn"] + (r["scam_total"] - r["scam_flagged"]) * 4 + (r["comp_total"] - r["before"]) * 5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("oof"); ap.add_argument("--save"); ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    oof, meta = pickle.load(open(a.oof, "rb"))
    for k in oof: oof[k].sort(key=lambda r: (r["k"], r["f"]))
    keys = list(oof)
    X = {k: features(oof[k]) for k in keys}; Y = {k: labels(oof[k], meta[k[0]]["label"] == "scam") for k in keys}
    ids = sorted({k[0] for k in keys}); fam = np.array([meta[i]["family"] for i in ids])
    P = {}
    for tr, te in GroupKFold(n_splits=a.folds).split(ids, groups=fam):
        trs, tes = {ids[i] for i in tr}, {ids[i] for i in te}
        Xt = np.vstack([X[k] for k in keys if k[0] in trs]); Yt = np.concatenate([Y[k] for k in keys if k[0] in trs])
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, l2_regularization=1.0, random_state=0).fit(Xt, Yt)
        for k in keys:
            if k[0] in tes: P[k] = m.predict_proba(X[k])[:, 1]
    VIEWS = sorted({k[1] for k in keys}); has_asr = any("asr_stream" in m for m in meta.values())
    slices = [("written text", lambda d: "asr_stream" not in d), ("ASR-style text", lambda d: "asr_stream" in d)] if has_asr else [("all", None)]

    def total(levels):
        t = 0
        for _, fn in slices:
            for v in VIEWS: t += cost(score(oof, meta, v, levels, fn))
        return t

    # hand-tuned rolling fusion on the same predictions (parameters as chosen by train_intent): the baseline
    from pharos.fusion import Fusion
    P0 = FusionParams(ema=0.6, peak_w=3, t_warn=0.5, t_scam=0.9, need_intents=3, comp_thr=0.7)
    base = {}
    for k, rows in oof.items():
        fu, out = Fusion(P0), []
        for r in rows: out.append({**r, "lvl": fu.update(r["p2"], r["p3"], r["pi"], r["comp"])[0]})
        base[k] = out
    grid = list(itertools.product((0.3, 0.4, 0.5, 0.6, 0.7), (0.6, 0.7, 0.8, 0.9, 0.95, 0.98)))
    res = {g: total(make_oof_levels(oof, P, Policy(*g))) for g in grid if g[1] >= g[0]}
    nb = lambda g: [h for h in res if abs(h[0] - g[0]) < 0.11 and abs(h[1] - g[1]) < 0.11]
    best = min(res, key=lambda g: (np.mean([res[h] for h in nb(g)]), res[g]))            # middle of a good region, as for the hand-tuned fusion
    print(f"cost (lower is better): hand-tuned rolling fusion {total(base)}   learned fusion {res[best]} at warn>={best[0]} scam>={best[1]}")
    L = make_oof_levels(oof, P, Policy(*best))
    for name, lv in (("hand-tuned", base), ("learned   ", L)):
        for sname, fn in slices:
            for v in VIEWS:
                r = score(oof, meta, v, lv, fn)
                print(f"[{name} {v:12s} {sname:14s}] scam flagged {r['scam_flagged']}/{r['scam_total']}  before compliance {r['before']}/{r['comp_total']}  "
                      f"benign warn {r['benign_warn']}/{r['benign_total']} scam {r['benign_scam']}/{r['benign_total']}  median lag {r['lag']:+.1f}")
    if a.save:
        import joblib
        Xa, Ya = np.vstack([X[k] for k in keys]), np.concatenate([Y[k] for k in keys])
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, l2_regularization=1.0, random_state=0).fit(Xa, Ya)
        joblib.dump({"model": m, "a": best[0], "b": best[1]}, a.save); print("saved", a.save)


if __name__ == "__main__":
    main()
