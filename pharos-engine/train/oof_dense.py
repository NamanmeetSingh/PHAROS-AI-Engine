"""Out-of-fold predictions of the dense member (sentence-encoder probe + kNN retrieval + zero-shot prototypes) on the same grouped folds as every other member, plus the
final model.
    python train/oof_dense.py --preset e5-small --oof cache/oof_dense_e5.pkl --final models/dense_e5.joblib
    python train/oof_dense.py --preset e5-small --no-probe --oof cache/oof_dense_e5_noprobe.pkl      (ablation: retrieval + zero-shot only; --no-knn / --no-zs likewise)
Presets (pharos.dense.PRESETS): e5-small (local), e5-base, bge-m3 (the design's encoder; Colab), muril/xlmr (raw encoders: untuned MuRIL embeddings are almost all alike, cosine
~0.99, so it is only useful as a probe, not for retrieval). The window text is the script-preserving one (`xr`)."""
import argparse, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import data as DT
from pharos.dense import DenseEncoder, DenseIntent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="e5-small"); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--only-fold", type=int, default=None)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--no-probe", action="store_true"); ap.add_argument("--no-knn", action="store_true"); ap.add_argument("--no-zs", action="store_true")
    ap.add_argument("--oof"); ap.add_argument("--final"); ap.add_argument("--limit", type=int, default=0, help="debug: at most this many training windows per fold")
    a = ap.parse_args()
    enc = DenseEncoder.preset(a.preset)
    flags = dict(use_probe=not a.no_probe, use_knn=not a.no_knn, use_zs=not a.no_zs)
    D = DT.load(); oof = {}; t0 = time.time()
    from sklearn.metrics import roc_auc_score
    for fi, (tr, te) in enumerate(DT.folds(D, a.folds)):
        if a.only_fold is not None and fi != a.only_fold: continue
        R = DT.train_rows([D[i] for i in tr])
        if a.limit: R = R[::max(1, len(R) // a.limit)]
        m = DenseIntent(enc, C=a.C, **flags).fit([r["xr"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
        print(f"fold {fi}: trained on {len(R)} windows ({time.time() - t0:.0f}s)", flush=True)
        for view, cond in DT.VIEWS:
            T = [s for i in te for s in DT.test_rows(D[i], view, cond)]
            p2, p3, pi = m.predict([s["xr"] for s in T])
            for s, x, y, z in zip(T, p2, p3, pi): oof.setdefault((s["id"], f"{view}/{cond}"), []).append({**s, "p2": x, "p3": y, "pi": z})
            y = np.array([s["risk"] >= 2 for s in T])
            print(f"  [{view}/{cond}] window risk>=2 AUC {roc_auc_score(y, p2):.3f}  P {y[p2 >= .5].mean():.2f}  R {(p2[y] >= .5).mean():.2f}  (n={len(y)})", flush=True)
    if a.oof:
        os.makedirs(os.path.dirname(os.path.abspath(a.oof)), exist_ok=True)
        pickle.dump((DT.slim(oof), DT.meta(D)), open(a.oof, "wb")); print("out-of-fold predictions ->", a.oof)
    if a.final:
        import joblib
        R = DT.train_rows(D)
        m = DenseIntent(enc, C=a.C, **flags).fit([r["xr"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
        joblib.dump(m, a.final); print("saved", a.final, f"({len(m.store)} windows in the vector store)")


if __name__ == "__main__":
    main()
