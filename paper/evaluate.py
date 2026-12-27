"""Reproduces the text-pipeline numbers of the paper from the released corpus and transcripts. CPU only.

    python paper/evaluate.py          # cross-validation, baselines, ablations, role-played call replay -> paper/results.txt

One deliberate difference from pharos-engine/train/train_intent.py: the fusion thresholds are chosen on four folds and
scored on the fifth, so no reported call took part in choosing its own thresholds. Out-of-fold predictions are cached in
pharos-engine/cache/paper_oof.pkl and the replay classifier next to them; delete both after changing the corpus or the model code.
The first run takes about 15 minutes on a 4-core laptop, later runs about 5."""
import collections, csv, itertools, os, pickle, random, re, sys
import joblib
import numpy as np
from joblib import Parallel, delayed

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ENG = os.path.join(ROOT, "pharos-engine")
sys.path[:0] = [ENG, os.path.join(ENG, "train")]
import data as DT                          # noqa: E402  corpus + grouped folds, same as train_intent.py
import train_intent as T                   # noqa: E402  samples(), run_fusion()
from pharos.fusion import FusionParams     # noqa: E402
from pharos.intent import INTENTS, IntentModel, noisify   # noqa: E402
from pharos.l1 import risk_from_hits, scan       # noqa: E402

KEYS = [f"{v}/{c}" for v, c in DT.VIEWS]   # split|mixed (speakers separated or not) / clean|noisy
AXES = [(0.4, 0.6), (3, 5), (0.5, 0.6, 0.7), (0.7, 0.8, 0.9), (2, 3), (0.5, 0.7)]     # the grid of train_intent.py
NAMES = ("ema", "peak_w", "t_warn", "t_scam", "need_intents", "comp_thr")
CELLS = list(itertools.product(*[range(len(a)) for a in AXES]))
NEIGH = [[CELLS.index(x) for x in [c] + [c[:i] + (c[i] + d,) + c[i + 1:] for i in range(len(c)) for d in (-1, 1)
          if 0 <= c[i] + d < len(AXES[i])]] for c in CELLS]
VARIANTS = {"full": {}, "no keyword features": dict(use_l1=False), "no retrieval features": dict(use_l2=False),
            "no corrupted copies": dict(noisy=False), "no speech-derived training": dict(asr=False),
            "another corruption draw": dict(draw=2)}      # not a removal: how much the counts move by chance
CACHE = os.path.join(ENG, "cache", "paper_oof.pkl")
MODEL = os.path.join(ENG, "cache", "paper_replay.joblib")   # trained here, without the dialogues modelled on the recordings


def params(cell):
    return {n: a[i] for n, a, i in zip(NAMES, AXES, cell)}


def samples(d, *args, **kw):
    """train_intent.samples with the dialogue's own id seeding the word corruption (as the shipped training does), rows then keyed by index"""
    return [{**r, "id": d["id"]} for r in T.samples({**d, "id": d["_id"]}, *args, **kw)]


def fit_fold(cfg, train, test):
    R = [s for is_asr, clean, noisy in train if cfg.get("asr", True) or not is_asr
         for s in clean + (noisy[cfg.get("draw", 1)] if cfg.get("noisy", True) else [])]
    m = IntentModel(use_l1=cfg.get("use_l1", True), use_l2=cfg.get("use_l2", True))
    m.fit([r["x"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
    out = {}
    for key, rows in test.items():
        p2, p3, pi = m.predict([s["x"] for s in rows])
        for s, a, b, c in zip(rows, p2, p3, pi):
            out.setdefault((s["id"], key), []).append(dict(k=s["k"], f=s["f"], risk=s["risk"], comp=s["comp"], p2=a, p3=b, pi=c))
    return out


def rules_oof(test):
    """keyword rules as the 'model': no training"""
    out = {}
    for key, rows in test.items():
        for s in rows:
            _, by, _ = scan(s["x"].replace("L_", ""))
            r = risk_from_hits(by)
            out.setdefault((s["id"], key), []).append(dict(k=s["k"], f=s["f"], risk=s["risk"], comp=s["comp"],
                                                           p2=0.8 * (r >= 2), p3=0.8 * (r >= 3), pi=np.array([by.get(i, 0) / 3 for i in INTENTS])))
    return out


def predictions(D):
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    folds = DT.folds(D)
    train = {i: [] for i in range(len(D))}
    test = {}
    for i, d in enumerate(D):
        for v in ("split", "mixed"):
            clean = samples(d, v)
            train[i].append(("asr_stream" in d, clean, {k: samples(d, v, noise=0.08, seed=k) for k in (1, 2)}))
            test[(i, f"{v}/clean")] = clean
            test[(i, f"{v}/noisy")] = samples(d, v, noise=0.08, seed=99)
    fold_test = [{k: [s for i in te for s in test[(i, k)]] for k in KEYS} for _, te in folds]
    jobs = [(name, f) for name in VARIANTS for f in range(len(folds))]
    res = Parallel(n_jobs=4, verbose=5)(delayed(fit_fold)(VARIANTS[n], [t for i in folds[f][0] for t in train[i]], fold_test[f]) for n, f in jobs)
    oof = {n: {} for n in VARIANTS}
    for (n, _), r in zip(jobs, res):
        oof[n].update(r)
    oof["keyword rules only"] = rules_oof({k: [s for i in range(len(D)) for s in test[(i, k)]] for k in KEYS})
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    pickle.dump(oof, open(CACHE, "wb"))
    return oof


def outcomes(oof, ids):
    """(cells, dialogues, views, 2) -> first turn with any alert / with SCAM, -1 if never"""
    out = np.full((len(CELLS), len(ids), len(KEYS), 2), -1, np.int16)
    for c, cell in enumerate(CELLS):
        P = FusionParams(**params(cell))
        for j, i in enumerate(ids):
            for v, key in enumerate(KEYS):
                fw, fs = T.run_fusion(oof[(i, key)], P)
                out[c, j, v] = (-1 if fw is None else fw, -1 if fs is None else fs)
    return out


def cost(out, scam, comp):
    """the selection cost of train_intent.py, per (cell, dialogue), summed over the four views"""
    fw, fs = out[..., 0], out[..., 1]
    before = (fw >= 0) & (fw < comp[None, :, None])
    s = 4 * (fw < 0) + 5 * ((comp[None, :, None] >= 0) & ~before)
    b = 3 * (fs >= 0) + (fw >= 0)
    return np.where(scam[None, :, None], s, b).sum(2)


def choose(C, mask):
    raw = C[:, mask].sum(1)
    return min(range(len(CELLS)), key=lambda c: (raw[NEIGH[c]].mean(), raw[c]))


def nested(oof, ids, scam, comp, folds):
    """-> (dialogues, views, 2) with thresholds chosen on the other folds, plus the chosen cell per fold"""
    out = outcomes(oof, ids)
    C = cost(out, scam, comp)
    res, chosen = np.zeros(out.shape[1:], np.int16), []
    for _, te in folds:
        mask = np.ones(len(ids), bool); mask[te] = False
        c = choose(C, mask); chosen.append(c); res[te] = out[c, te]
    every = choose(C, np.ones(len(ids), bool))
    return res, chosen, out[every], every


class Stats:
    """call-level metrics with 95 % intervals from a bootstrap over story families (calls of one family are not independent)"""
    def __init__(self, D, B=4000):
        fams = sorted({d["family"] for d in D})
        self.F = np.zeros((len(D), len(fams)))
        for i, d in enumerate(D):
            self.F[i, fams.index(d["family"])] = 1
        self.idx = np.random.default_rng(0).integers(0, len(fams), (B, len(fams)))
        self.nfam = len(fams)

    def draws(self, num, den):
        n, d = (num @ self.F)[self.idx].sum(1), (den @ self.F)[self.idx].sum(1)
        return n / np.maximum(d, 1)

    def show(self, num, den):
        lo, hi = np.percentile(self.draws(num, den), [2.5, 97.5])
        return f"{int(num.sum()):>3d}/{int(den.sum()):<3d} {100 * num.sum() / den.sum():5.1f}% [{100 * lo:4.1f}-{100 * hi:5.1f}]"

    def diff(self, a, b, den):
        x = self.draws(a, den) - self.draws(b, den)
        lo, hi = np.percentile(x, [2.5, 97.5])
        return f"{100 * (a.sum() - b.sum()) / den.sum():+5.1f} pts [{100 * lo:+5.1f},{100 * hi:+5.1f}]"


def metrics(res, scam, comp, slice_, view=0):
    fw, fs = res[:, view, 0], res[:, view, 1]
    s, b = scam & slice_, ~scam & slice_
    hc = s & (comp >= 0)
    return dict(alerted=((fw >= 0) & s, s), before=((fw >= 0) & (fw < comp) & hc, hc),
                benign_alert=((fw >= 0) & b, b), benign_scam=((fs >= 0) & b, b))


def fit_replay_model(D, cell):
    """the classifier used on the role-played calls: every corpus dialogue, clean + corrupted copies (model files are not in git)"""
    if os.path.exists(MODEL):
        return
    R = [s for d in D for v in ("split", "mixed") for s in samples(d, v) + samples(d, v, noise=0.08, seed=1)]
    m = IntentModel().fit([r["x"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
    joblib.dump({"model": m, "fusion": params(CELLS[cell])}, MODEL)


def recordings():
    """-> {id: (label, [(time, word)])} from the released draft transcripts"""
    rec = os.path.join(ROOT, "Recordings")
    calls = {}
    for r in csv.DictReader(open(os.path.join(rec, "labels.csv"), encoding="utf-8-sig")):
        words = []
        for line in open(os.path.join(rec, "transcripts", r["id"] + ".txt"), encoding="utf-8"):
            m = re.match(r"\[\s*([\d.]+)-\s*([\d.]+)\]\s*(.*)", line)
            if m:
                a, b, w = float(m[1]), float(m[2]), m[3].split()
                words += [(a + (b - a) * (k + 0.5) / len(w), x) for k, x in enumerate(w)]
        calls[r["id"]] = (r["label (scam | non_scam)"], words)
    return calls


def engine():
    """the engine with speech recognition replaced by whatever text is put in cur[0]"""
    from pharos.engine import Engine
    cur = [""]
    return Engine(lambda pcm, state: ({"w": cur[0]}, "en", 1.0), MODEL, vad=False), cur


def replay(eng, cur, cid, words, corrupt=None):
    """one call in 5 s steps -> [(seconds, verdict)]"""
    from pharos.engine import Chunk
    eng.start_call(cid)
    res = []
    for n in range(int(words[-1][0] // 5) + 1):
        cur[0] = " ".join(x for t, x in words if 5 * n <= t < 5 * n + 5)
        if corrupt:
            cur[0] = corrupt(cur[0])
        res.append((5 * n + 5, eng.on_chunk(Chunk(cid, n, "mixed", n * 5000, np.zeros(80000, np.float32)))))
    eng.end_call(cid)
    return res


def corrupted(rate, seed):
    """all calls with words dropped, misspelt and split -> [(label, reached warn, reached scam)]"""
    eng, cur = engine()
    eng.model.key_phrase = lambda *a, **k: None                    # the explanation does not change the level and is slow
    res = []
    for cid, (lab, words) in recordings().items():
        rng = random.Random(f"{seed}{cid}")
        levels = {v.level for _, v in replay(eng, cur, cid, words, lambda t: noisify(t, rng, rate, rate * 0.8, rate * 0.4))}
        res.append((lab, levels != {"safe"}, "scam" in levels))
    return res


def replay_calls(out):
    out("\nRole-played calls, draft transcripts replayed (classifier trained without the dialogues modelled on these calls)")
    eng, cur = engine()
    nlp, curve, alert = [], {}, None
    for cid, (lab, words) in recordings().items():
        first = {}
        for t, v in replay(eng, cur, cid, words):
            nlp.append(v.nlp_ms)
            curve.setdefault(cid, []).append(f"({t},{v.score:.2f})")
            if v.level != "safe":
                first.setdefault("warn", t)
            if v.level == "scam":
                first.setdefault("scam", t)
                if cid == "r18" and alert is None:
                    alert = f"{v.reason} | {v.evidence}"
        out(f"  {cid} {lab:8s} warn@{first.get('warn', '-')!s:>4s}  scam@{first.get('scam', '-')!s:>4s}")
    for cid in ("r18", "r11", "r12"):                              # coordinates of the call-timeline figure
        out(f"  score over time {cid}: {''.join(curve[cid])}")
    out(f"  first scam alert of r18: {alert}")
    out(f"  text stage (classifier + rules + retrieval + fusion + explanation) on this CPU: median {np.median(nlp):.0f} ms, p95 {np.percentile(nlp, 95):.0f} ms per chunk")
    out("\nSame calls with corrupted transcripts, 10 random seeds each (7 scam, 3 benign calls)")
    jobs = [(r, s) for r in (0.08, 0.15, 0.25) for s in range(10)]
    res = Parallel(n_jobs=4)(delayed(corrupted)(r, s) for r, s in jobs)
    for rate in (0.08, 0.15, 0.25):
        rows = [x for (r, _), part in zip(jobs, res) if r == rate for x in part]
        sc, be = [x for x in rows if x[0] == "scam"], [x for x in rows if x[0] != "scam"]
        out(f"  word-drop rate {rate:.2f}: scam alerted {sum(w for _, w, _ in sc)}/{len(sc)}, reached SCAM {sum(c for _, _, c in sc)}/{len(sc)}; "
            f"benign warned {sum(w for _, w, _ in be)}/{len(be)}, reached SCAM {sum(c for _, _, c in be)}/{len(be)}")


def main():
    lines = []

    def out(s=""):
        print(s, flush=True); lines.append(s)

    D = DT.load()
    ids = list(range(len(D)))                                    # dialogue index is the id used in the test windows
    for i, d in enumerate(D):
        d["_id"] = d["id"]; d["id"] = i
    folds = DT.folds(D)
    oof = predictions(D)
    scam = np.array([d["label"] == "scam" for d in D])
    comp = np.array([-1 if d.get("compromise_turn") is None else d["compromise_turn"] for d in D])
    risk0 = np.array([-1 if d.get("first_risk_turn") is None else d["first_risk_turn"] for d in D])
    speech = np.array(["asr_stream" in d for d in D])
    S = Stats(D)
    out(f"corpus: {len(D)} dialogues = {int((~speech).sum())} written + {int(speech.sum())} speech-derived, {S.nfam} story families; "
        f"speech-derived: {int((speech & scam).sum())} scam, {int((speech & ~scam).sum())} benign")

    RES = Parallel(n_jobs=4)(delayed(nested)(oof[n], ids, scam, comp, folds) for n in oof)
    RES = dict(zip(oof, RES))
    full, chosen, tuned_all, cell_all = RES["full"]
    out("thresholds chosen per held-out fold: " + " | ".join(str(params(CELLS[c])) for c in chosen))

    for name, sl in (("speech-derived", speech), ("written", ~speech)):
        out(f"\n=== {name} text, speakers separated ===   alerted | alerted before compromise | benign alerted | benign at SCAM | window AUC")
        for v, (res, *_) in RES.items():
            m = metrics(res, scam, comp, sl)
            rows = [r for i in ids if sl[i] for r in oof[v][(i, "split/clean")]]
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score([r["risk"] >= 2 for r in rows], [r["p2"] for r in rows])
            out(f"  {v:28s} " + " | ".join(S.show(*m[k]) for k in m) + f" | {auc:.3f}")
        m = metrics(tuned_all, scam, comp, sl)
        out(f"  {'full, thresholds tuned on all':28s} " + " | ".join(S.show(*m[k]) for k in m))
        m = metrics(full, scam, comp, sl, view=2)
        out(f"  {'full, speakers not separated':28s} " + " | ".join(S.show(*m[k]) for k in m))
        out("  paired differences, full minus variant (alerted | before compromise | benign alerted)")
        a = metrics(full, scam, comp, sl)
        for v, (res, *_) in RES.items():
            if v == "full":
                continue
            b = metrics(res, scam, comp, sl)
            out(f"  {v:28s} " + " | ".join(S.diff(a[k][0], b[k][0], a[k][1]) for k in ("alerted", "before", "benign_alert")))
        b = metrics(full, scam, comp, sl, view=2)
        out(f"  {'speakers not separated':28s} " + " | ".join(S.diff(a[k][0], b[k][0], a[k][1]) for k in ("alerted", "before", "benign_alert")))
        fw = full[:, 0, 0]
        for what, mask in (("missed scam", scam & sl & (fw < 0)), ("benign alerted", ~scam & sl & (fw >= 0))):
            c = collections.Counter(D[i]["scenario"] for i in ids if mask[i])
            out(f"  {what} by scenario: " + ", ".join(f"{k} {n}" for k, n in c.most_common()))
        lag = (fw - risk0)[scam & sl & (fw >= 0)]
        out(f"  turns from the first risky turn to the first alert (full): median {np.median(lag):+.0f}, quartiles {np.percentile(lag, 25):+.0f} / {np.percentile(lag, 75):+.0f}")

    out("\n=== fusion parts removed (same predictions and fold thresholds; speech-derived, speakers separated) ===")
    for name, over in (("full", {}), ("no smoothing", dict(ema=0.0)), ("no peak memory", dict(peak_w=1)), ("one tactic is enough", dict(need_intents=1)),
                       ("no compliance rule", dict(comp_thr=2.0)), ("no memory at all", dict(ema=0.0, peak_w=1, need_intents=1, comp_thr=2.0))):
        res = full.copy()
        for f, (_, te) in enumerate(folds):
            P = FusionParams(**{**params(CELLS[chosen[f]]), **over})
            for i in te:
                fw, fs = T.run_fusion(oof["full"][(int(i), "split/clean")], P)
                res[i, 0] = (-1 if fw is None else fw, -1 if fs is None else fs)
        m = metrics(res, scam, comp, speech)
        out(f"  {name:28s} " + " | ".join(S.show(*m[k]) for k in m))

    out("\n=== by language (full, speakers separated) ===   alerted | benign alerted")
    for name, sl in (("speech-derived", speech), ("written", ~speech)):
        for lang in ("en", "hi", "pa", "hinglish", "punglish"):
            m = metrics(full, scam, comp, sl & np.array([d["language"] == lang for d in D]))
            if m["alerted"][1].sum():
                out(f"  {name:15s} {lang:9s} {S.show(*m['alerted'])} | {S.show(*m['benign_alert'])}")

    fit_replay_model(D, cell_all)
    replay_calls(out)
    open(os.path.join(ROOT, "paper", "results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
