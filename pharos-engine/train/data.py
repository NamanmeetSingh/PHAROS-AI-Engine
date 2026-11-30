"""Shared data access for the new training scripts: the dialogue corpus, the window builder and the grouped folds (identical to train_intent.py, so every member
of the ensemble is cross-validated on exactly the same split and its out-of-fold predictions can be stacked)."""
import json, os, sys
import numpy as np
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import train_intent as T   # noqa: E402  (samples(), run_fusion(), evaluate())
from pharos.intent import INTENTS   # noqa: E402

DATA = os.path.join(HERE, "..", "data-v2")
VIEWS = [(v, c) for v in ("split", "mixed") for c in ("clean", "noisy")]


def load(no_mirrors=True, extra=("asr_roundtrip.jsonl",)):
    D = [json.loads(l) for l in open(os.path.join(DATA, "dialogues.jsonl"), encoding="utf-8-sig")]
    if no_mirrors: D = [d for d in D if not str(d.get("note", "")).startswith("mirrors")]
    for f in extra: D += [json.loads(l) for l in open(os.path.join(DATA, f), encoding="utf-8-sig")]
    keep = {d["id"] for d in D if "asr_stream" not in d}
    return [d for d in D if "asr_stream" not in d or d["id"].split("__asr_")[0] in keep]


def folds(D, n=5):
    fam = np.array([d["family"] for d in D]); ids = [d["id"] for d in D]
    return list(GroupKFold(n_splits=n).split(ids, groups=fam))


def train_rows(ds, noise=0.08):
    """training windows: both views, clean + one ASR-corrupted copy of each (as train_intent.py)"""
    return [s for d in ds for v in ("split", "mixed") for s in T.samples(d, v) + T.samples(d, v, noise=noise, seed=1)]


def test_rows(d, view, cond, noise=0.08):
    return T.samples(d, view, noise=noise if cond == "noisy" else 0.0, seed=99)


def labels(rows):
    """(n, 9) float matrix in pharos.online.HEADS order: risk>=2, risk==3, 7 intents"""
    return np.array([[float(r["risk"] >= 2), float(r["risk"] >= 3)] + [float(v) for v in r["ints"]] for r in rows])


def slim(oof):
    """the format of train_intent.py --dump-oof, keyed (dialogue id, 'view/cond')"""
    return {k: [{f: r[f] for f in ("k", "f", "risk", "ints", "comp", "p2", "p3", "pi")} for r in rs] for k, rs in oof.items()}


def meta(D):
    return {d["id"]: {k: d[k] for k in ("label", "family", "language", "first_risk_turn", "compromise_turn", "asr_stream") if k in d} for d in D}
