"""Ablations of the fusion stage and a no-learning baseline, on the same out-of-fold window predictions the full system is judged on.

    python train_intent.py --no-mirrors --extra ../data-v2/asr_roundtrip.jsonl --dump-oof ../cache/oof.pkl
    python ablate.py ../cache/oof.pkl

(The classifier ablations - no L1 features, no L2 retrieval, no corrupted training copies, no ASR-style training data - are train_intent.py flags.)
Rows: the full fusion; each of its parts removed on its own; the classifier alone (a window is a verdict, no rolling memory at all); and keyword rules alone
(L1 patterns, no trained model) with and without the rolling fusion."""
import json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from pharos.fusion import FusionParams
from pharos.intent import INTENTS
from pharos.l1 import risk_from_hits, scan
from train_intent import evaluate, samples

FULL = dict(ema=0.6, peak_w=3, t_warn=0.5, t_scam=0.9, need_intents=3, comp_thr=0.7)
VARIANTS = [
    ("full rolling fusion", {}),
    ("- no smoothing (ema 0)", dict(ema=0.0)),
    ("- no peak memory", dict(peak_w=1)),
    ("- no distinct-tactic rule (1 tactic is enough)", dict(need_intents=1)),
    ("- no victim-compliance rule", dict(comp_thr=2.0)),
    ("classifier alone: every window is a verdict", dict(ema=0.0, peak_w=1, need_intents=1, comp_thr=2.0)),
]


def l1_oof(meta, dialogues):
    """keyword rules as a 'model': p2/p3/per-intent from L1 hits, no training."""
    out = {}
    for d in dialogues:
        if d["id"] not in meta: continue
        for view in ("split", "mixed"):
            rows = []
            for s in samples(d, view):
                _, by, _ = scan(s["x"].replace("L_", ""))
                r = risk_from_hits(by)
                rows.append(dict(k=s["k"], f=s["f"], risk=s["risk"], comp=s["comp"], p2=0.8 * (r >= 2), p3=0.8 * (r >= 3), pi=np.array([by.get(i, 0) / 3 for i in INTENTS])))
            out[(d["id"], f"{view}/clean")] = rows
    return out


def table(title, oof, meta, variants, views=("split/clean", "mixed/clean")):
    asr = any("asr_stream" in m for m in meta.values())
    slices = [("written", lambda d: "asr_stream" not in d)] + ([("ASR-style", lambda d: "asr_stream" in d)] if asr else [])
    print(f"\n{title}")
    print(f"{'':52s} " + "  ".join(f"{sn[:7]:7s}/{v[:5]:5s} flagged  before  warn  scam" for sn, _ in slices for v in views))
    for name, over in variants:
        cells = []
        for sn, fn in slices:
            for v in views:
                r = evaluate(oof, meta, v, FusionParams(**{**FULL, **over}), fn)
                cells.append(f"{r['scam_flagged']:>3d}/{r['scam_total']:<3d}  {r['before']:>2d}/{r['comp_total']:<2d}  {r['benign_warn']:>3d}  {r['benign_scam']:>3d}")
        print(f"{name:52s} " + "   |   ".join(cells))


def main():
    oof, meta = pickle.load(open(sys.argv[1], "rb"))
    for k in oof:
        oof[k].sort(key=lambda r: (r["k"], r["f"]))
    table("Fusion ablations (same out-of-fold predictions; columns: scam calls flagged | alert before the victim complied | benign calls warned | benign calls scam)", oof, meta, VARIANTS)
    here = os.path.dirname(os.path.abspath(__file__))
    D = [json.loads(l) for l in open(os.path.join(here, "..", "data-v2", "dialogues.jsonl"), encoding="utf-8-sig")]
    D = [d for d in D if not str(d.get("note", "")).startswith("mirrors")]
    for f in ("asr_roundtrip.jsonl",):
        D += [json.loads(l) for l in open(os.path.join(here, "..", "data-v2", f), encoding="utf-8-sig")]
    base = l1_oof(meta, D)
    for k in base: base[k].sort(key=lambda r: (r["k"], r["f"]))
    table("Keyword rules only (no trained model)", base, meta, [("rules + rolling fusion", {}), ("rules alone: every window is a verdict", VARIANTS[-1][1])], views=("split/clean", "mixed/clean"))


if __name__ == "__main__":
    main()
