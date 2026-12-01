"""Train/evaluate intent classifier + fusion on data-v2/dialogues.jsonl with GROUP cross-validation by story family.
    python train_intent.py [--no-mirrors] [--save ../models/intent.joblib]
--no-mirrors drops dialogues written after reading the real recordings (see data-v2/authoring.py), so the
real recordings stay an independent test. Metrics are per call: scam detected (level 'scam'), alert before the
victim complied, benign calls wrongly raised to 'warn'/'scam', and time-to-alert in dialogue turns."""
import argparse, itertools, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pharos.fusion import Fusion, FusionParams
import random
from pharos.intent import INTENTS, IntentModel, noisify, window, window_raw
from pharos.l1 import compliance
from pharos.text import digit_run, normalize


def samples(d, view, cuts=(0.5, 1.0), noise=0.0, seed=0):
    """Windows at chunk-like cut points through the dialogue. Label = strongest remote turn contributing >= 6 words."""
    out = []
    for k, t in enumerate(d["turns"]):
        n = len(t["text"].split())
        for f in cuts:
            m = max(1, int(round(n * f)))
            part = " ".join(t["text"].split()[:m])
            hist = [(x["spk"], x["text"]) for x in d["turns"][:k]] + [(t["spk"], part)]
            contrib = [(x["spk"], len(x["text"].split()), x) for x in d["turns"][:k]] + [(t["spk"], m, t)]
            risk, ints, left = 0, set(), 60
            for spk, nw, x in reversed(contrib):
                if left <= 0: break
                if spk == "remote" and min(nw, left) >= 6:
                    risk = max(risk, x["risk"]); ints |= set(x["intents"])
                left -= nw
            loc = next((x for s, x in reversed(hist) if s == "local"), "")
            comp = compliance(normalize(loc), digit_run(loc)) if view == "split" else 0.0  # mixed audio: no speaker -> no compliance cue
            x, xr = window(hist, view), window_raw(hist, view)
            if noise:
                x = noisify(x, random.Random(f"{seed}{d['id']}{k}{f}{view}"), noise, noise * 0.8, noise * 0.4)
                xr = noisify(xr, random.Random(f"{seed}{d['id']}{k}{f}{view}r"), noise, noise * 0.8, noise * 0.4)
            out.append(dict(fam=d["family"], x=x, xr=xr, risk=risk, ints=[int(i in ints) for i in INTENTS], id=d["id"], k=k, f=f, comp=comp,
                            hard=bool(d.get("hard_negative", False)), lang=d.get("language", "")))
    return out


def run_fusion(rows, params):
    fu, first_warn, first_scam = Fusion(params), None, None
    for r in sorted(rows, key=lambda r: (r["k"], r["f"])):
        lvl, _, _ = fu.update(r["p2"], r["p3"], r["pi"], r["comp"])
        if lvl != "safe" and first_warn is None: first_warn = r["k"]
        if lvl == "scam" and first_scam is None: first_scam = r["k"]
    return first_warn, first_scam


def evaluate(oof, byid, view, params, only=None):
    tp = fn = bw = bs = nb = 0; before = tot = 0; lag = []
    for (i, v), rows in oof.items():
        if v != view: continue
        d = byid[i]
        if only and not only(d): continue
        fw, fs = run_fusion(rows, params)
        if d["label"] == "scam":
            if fs is not None or fw is not None: tp += 1; lag.append((fs if fs is not None else fw) - d["first_risk_turn"])
            else: fn += 1
            if d["compromise_turn"] is not None:
                tot += 1; before += (fs is not None and fs < d["compromise_turn"]) or (fw is not None and fw < d["compromise_turn"])
        else:
            nb += 1; bw += fw is not None; bs += fs is not None
    return dict(scam_flagged=tp, scam_total=tp + fn, benign_warn=bw, benign_scam=bs, benign_total=nb, before=before, comp_total=tot,
                lag=float(np.median(lag)) if lag else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data-v2", "dialogues.jsonl"))
    ap.add_argument("--no-mirrors", action="store_true")
    ap.add_argument("--save"); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--extra", nargs="*", default=[], help="more dialogue files (e.g. tts_roundtrip output with ASR-style text); trained on, and reported separately")
    ap.add_argument("--no-l2", action="store_true", help="ablation: drop the L2 retrieval features")
    ap.add_argument("--no-l1", action="store_true", help="ablation: drop the L1 keyword features")
    ap.add_argument("--no-noisy-train", action="store_true", help="ablation: no ASR-style corrupted copies in the training set")
    ap.add_argument("--extra-eval-only", action="store_true", help="ablation: the ASR-style dialogues are test data only, never trained on")
    ap.add_argument("--dump-oof", help="pickle the out-of-fold window predictions + dialogue metadata (input of train_fusion.py)")
    ap.add_argument("--noise", type=float, default=0.08, help="ASR-style corruption rate for training copies and the noisy test condition")
    a = ap.parse_args()
    D = [json.loads(l) for l in open(a.data, encoding="utf-8-sig")]
    if a.no_mirrors: D = [d for d in D if not str(d.get("note", "")).startswith("mirrors")]
    for f in a.extra: D += [json.loads(l) for l in open(f, encoding="utf-8-sig")]
    if a.extra:  # an ASR copy is only usable if its written original survived the filters above (same family anyway)
        keep = {d["id"] for d in D if "asr_stream" not in d}; D = [d for d in D if "asr_stream" not in d or d["id"].split("__asr_")[0] in keep]
    byid = {d["id"]: d for d in D}
    # training set = clean windows + one noisy copy of each (so the model has seen ASR-like errors)
    build = lambda ds: [s for d in ds if not (a.extra_eval_only and "asr_stream" in d) for v in ("split", "mixed")
                        for s in samples(d, v) + ([] if a.no_noisy_train else samples(d, v, noise=a.noise, seed=1))]
    fam = np.array([d["family"] for d in D]); ids = [d["id"] for d in D]
    oof, VIEWS = {}, [(v, c) for v in ("split", "mixed") for c in ("clean", "noisy")]
    for tr, te in GroupKFold(n_splits=a.folds).split(ids, groups=fam):
        R = build([D[i] for i in tr])
        m = IntentModel(use_l2=not a.no_l2, use_l1=not a.no_l1).fit([r["x"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
        for view, cond in VIEWS:
            T = [s for i in te for s in samples(D[i], view, noise=a.noise if cond == "noisy" else 0.0, seed=99)]
            p2, p3, pi = m.predict([s["x"] for s in T])
            for s, a2, a3, ai in zip(T, p2, p3, pi): oof.setdefault((s["id"], f"{view}/{cond}"), []).append({**s, "p2": a2, "p3": a3, "pi": ai})
    if a.dump_oof:
        import pickle
        meta = {d["id"]: {k: d[k] for k in ("label", "family", "language", "first_risk_turn", "compromise_turn", "asr_stream") if k in d} for d in D}
        slim = {k: [{f: r[f] for f in ("k", "f", "risk", "ints", "comp", "p2", "p3", "pi")} for r in rs] for k, rs in oof.items()}
        os.makedirs(os.path.dirname(os.path.abspath(a.dump_oof)), exist_ok=True)   # the Colab upload has no cache/ folder
        pickle.dump((slim, meta), open(a.dump_oof, "wb"))
    for view, cond in VIEWS:
        key = f"{view}/{cond}"
        rows = [r for (i, v), rs in oof.items() if v == key for r in rs]
        y, p = np.array([r["risk"] >= 2 for r in rows]), np.array([r["p2"] for r in rows])
        pr, rc, f1, _ = precision_recall_fscore_support(y, p >= 0.5, average="binary")
        print(f"[{key:12s}] window risk>=2: AUC={roc_auc_score(y, p):.3f} P={pr:.2f} R={rc:.2f} F1={f1:.2f} (n={len(y)}, {len(D)} dialogues, {len(set(fam))} families)")
    # tune the few fusion parameters on the out-of-fold predictions (split view), report both views
    axes = [(0.4, 0.6), (3, 5), (0.5, 0.6, 0.7), (0.7, 0.8, 0.9), (2, 3), (0.5, 0.7)]
    names = ("ema", "peak_w", "t_warn", "t_scam", "need_intents", "comp_thr")
    mk_params = lambda c: FusionParams(**{n: ax[i] for n, ax, i in zip(names, axes, c)})
    slices = [("all", None)] if not a.extra else [("written text", lambda d: "asr_stream" not in d), ("ASR-style text", lambda d: "asr_stream" in d)]
    def cost(P):  # one score over every view, noise condition and text type, so the choice is not tuned to a single slice
        tot = 0
        for _, fn in slices:
            for view, cond in VIEWS:
                r = evaluate(oof, byid, f"{view}/{cond}", P, fn)
                tot += r["benign_scam"] * 3 + r["benign_warn"] + (r["scam_total"] - r["scam_flagged"]) * 4 + (r["comp_total"] - r["before"]) * 5
        return tot
    # Pick the middle of a good region, not the single lowest cell: a cell's cost is averaged with its one-step neighbours, so a setting that only
    # works because one call sits exactly on a threshold (a score of 0.899 vs 0.900) is not chosen. The raw cost breaks ties.
    cells = list(itertools.product(*[range(len(ax)) for ax in axes]))
    raw = {c: cost(mk_params(c)) for c in cells}
    nb = lambda c: [c] + [c[:i] + (c[i] + d,) + c[i + 1:] for i in range(len(c)) for d in (-1, 1) if 0 <= c[i] + d < len(axes[i])]
    best = mk_params(min(cells, key=lambda c: (np.mean([raw[n] for n in nb(c)]), raw[c])))
    print("best fusion params:", best)
    for sname, fn in slices:
        for view, cond in VIEWS:
            r = evaluate(oof, byid, f"{view}/{cond}", best, fn)
            print(f"[{view}/{cond:5s} {sname}] FUSION  scam flagged {r['scam_flagged']}/{r['scam_total']}  alert before victim complied {r['before']}/{r['comp_total']}  "
                  f"benign warn {r['benign_warn']}/{r['benign_total']} scam {r['benign_scam']}/{r['benign_total']}  median lag vs first risk turn {r['lag']:+.1f}")
    # by language (split/clean): the Hindi/Punjabi text is the least reviewed part of the data, so check it is not the weak spot
    for lang in sorted({d["language"] for d in D}):
        r = evaluate(oof, byid, "split/clean", best, lambda d, l=lang: d["language"] == l)
        print(f"[{lang:9s}] scam flagged {r['scam_flagged']}/{r['scam_total']}  before compliance {r['before']}/{r['comp_total']}  "
              f"benign warn {r['benign_warn']}/{r['benign_total']} scam {r['benign_scam']}/{r['benign_total']}")
    # which calls does the best fusion get wrong? (split/clean view)
    wrong = []
    for (i, v), rows in oof.items():
        if v != "split/clean": continue
        d = byid[i]; fw, fs = run_fusion(rows, best)
        if d["label"] == "benign" and fs is not None: wrong.append(f"FALSE-SCAM {i} [{d['family']}] at turn {fs}")
        elif d["label"] == "benign" and fw is not None: wrong.append(f"false-warn {i} [{d['family']}] ({d['language']}) at turn {fw}")
        if d["label"] == "scam" and fw is None and fs is None: wrong.append(f"MISSED {i} [{d['family']}]")
    print("errors:\n  " + "\n  ".join(sorted(wrong)))
    if a.save:
        import joblib
        R = build(D)
        m = IntentModel(use_l2=not a.no_l2, use_l1=not a.no_l1).fit([r["x"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        from pharos.online import ReplayMemory   # training windows kept for rehearsal and for the validation gate of the online learner (pharos/online.py)
        replay = ReplayMemory.from_rows(R, keep=4000, seed=0).to_dict()
        joblib.dump({"model": m, "fusion": best.__dict__, "replay": replay}, a.save); print("saved", a.save, "trained on", len(D), "dialogues; replay memory", len(replay["texts"]))


if __name__ == "__main__":
    main()
