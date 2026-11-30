"""Offline retrain from the users' Real scam / False alarm answers: the second half of 'learning on the go'.

pharos/online.py moves the head weights between retrains, but over a FIXED vocabulary: a word that only appears in a new scam script can never get a weight. This script
refits the whole TF-IDF model (vocabulary, retrieval base, all heads) on the training corpus + the stored, digit-scrubbed feedback windows, and PROMOTES it only if grouped
cross-validation, run with and without the feedback windows on the same folds, says call-level behaviour is no worse. Feedback windows only ever join training folds.

    python train/retrain_from_feedback.py --state models/state                          # report only
    python train/retrain_from_feedback.py --state models/state --out models/intent.joblib   # promote if the gate passes (the old file is kept as .bak)

Labels. A False alarm is strong evidence: the window is benign for every head. A Real scam only vouches for risk; tactics the rules did not confirm are filled with the
current model's own prediction (self-training), never invented.
Known limit: a feedback window may resemble a corpus dialogue, which would flatter the candidate; the gate can therefore reject harm but cannot prove a gain."""
import argparse, json, os, shutil, sys, time
import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import data as Dt            # noqa: E402  (same corpus, windows and folds as train_intent.py)
import train_intent as T     # noqa: E402
from pharos.fusion import FusionParams   # noqa: E402
from pharos.intent import INTENTS, IntentModel   # noqa: E402
from pharos.online import ReplayMemory   # noqa: E402


def stored_feedback(state_dir):
    """-> [dict(x, xr, y(9), m(9), call)] from the online learner's state and from the knowledge-base file; one row per distinct window (latest answer wins)"""
    rows = {}
    kb = os.path.join(state_dir, "kb_live.json")
    if os.path.exists(kb):
        for e in json.load(open(kb, encoding="utf-8")):
            y, m = np.zeros(9), np.ones(9, bool)
            if e["r"] >= 2: y[0], y[1], m[1:] = 1, float(e["r"] >= 3), False; m[1] = True
            rows[e["t"]] = dict(x=e["t"], xr=e.get("tr", e["t"]), y=y, m=m, call="kb")
    online = os.path.join(state_dir, "online", "state.joblib")
    if os.path.exists(online):                                     # richer labels: these override the knowledge-base entry of the same window
        for r in joblib.load(online)["feedback_rows"]:
            rows[r["t"]] = dict(x=r["t"], xr=r["tr"], y=np.asarray(r["y"], float), m=np.asarray(r["m"], bool), call=r["call"])
    return list(rows.values())


def to_samples(rows, model, repeat=2):
    """feedback rows -> training samples in train_intent's format; unconfirmed tactics of a scam window = the current model's prediction"""
    if not rows: return []
    pi = model.predict([r["x"] for r in rows])[2]
    out = []
    for r, p in zip(rows, pi):
        scam = bool(r["y"][0] > 0.5)
        risk = (3 if r["m"][1] and r["y"][1] > 0.5 else 2) if scam else 0
        ints = [int(r["y"][2 + k] > 0.5) if r["m"][2 + k] else int(p[k] >= 0.5) for k in range(len(INTENTS))]
        out += [dict(x=r["x"], xr=r["xr"], risk=risk, ints=ints, fam="fb:" + r["call"], hard=not scam)] * repeat
    return out


def fit(rows):
    return IntentModel().fit([r["x"] for r in rows], [r["risk"] for r in rows], [r["ints"] for r in rows], [r["fam"] for r in rows])


def cross_validate(D, extra, params, n_folds=5, noise=0.08):
    """call-level counts summed over the four views, for a model trained on (fold's corpus + extra)"""
    byid = {d["id"]: d for d in D}; oof = {}
    for tr, te in Dt.folds(D, n_folds):
        m = fit(Dt.train_rows([D[i] for i in tr], noise) + extra)
        for view, cond in Dt.VIEWS:
            S = [s for i in te for s in Dt.test_rows(D[i], view, cond, noise)]
            p2, p3, pi = m.predict([s["x"] for s in S])
            for s, a, b, c in zip(S, p2, p3, pi): oof.setdefault((s["id"], f"{view}/{cond}"), []).append({**s, "p2": a, "p3": b, "pi": c})
    tot = {}
    for view, cond in Dt.VIEWS:
        for k, v in T.evaluate(oof, byid, f"{view}/{cond}", params).items():
            if k != "lag": tot[k] = tot.get(k, 0) + v
    return tot


def gate(base, cand, gained=True, slack=0.01):
    """-> list of reasons to refuse. Benign calls alerted / raised to SCAM and scams caught (at all, and in time) may not get worse by more than `slack` of their total.
    gained=False (the candidate answers the stored feedback no better than the current model): then nothing justifies a change, and no count may be worse at all."""
    why = []
    worse = cand["benign_warn"] > base["benign_warn"] or cand["benign_scam"] > base["benign_scam"] or cand["scam_flagged"] < base["scam_flagged"] or cand["before"] < base["before"]
    if not gained and worse: why.append("no gain on the stored feedback to justify a worse count")
    if cand["benign_warn"] - base["benign_warn"] > slack * base["benign_total"]: why.append("more benign calls alerted")
    if cand["benign_scam"] > base["benign_scam"] + slack * base["benign_total"] / 2: why.append("more benign calls raised to SCAM")
    if base["scam_flagged"] - cand["scam_flagged"] > slack * base["scam_total"]: why.append("fewer scams flagged")
    if base["before"] - cand["before"] > slack * base["comp_total"]: why.append("fewer alerts before the victim complied")
    return why


def accuracy(model, samples):
    if not samples: return float("nan")
    p2 = model.predict([s["x"] for s in samples])[0]
    return float(np.mean((p2 >= 0.5) == np.array([s["risk"] >= 2 for s in samples])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", help="the server's PHAROS_STATE folder")
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "intent.joblib"))
    ap.add_argument("--out", help="write the promoted model here (omit to only report)")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--min-windows", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: return selftest()
    if not a.state: ap.error("--state is required")
    rows = stored_feedback(a.state)
    if len(rows) < a.min_windows: print(f"{len(rows)} feedback windows stored; at least {a.min_windows} needed. Nothing to do."); return
    B = joblib.load(a.model); extra = to_samples(rows, B["model"]); params = FusionParams(**B["fusion"])
    D = Dt.load(no_mirrors=False)
    print(f"{len(rows)} feedback windows ({sum(r['y'][0] > 0.5 for r in rows)} scam, {sum(r['y'][0] <= 0.5 for r in rows)} benign) + {len(D)} corpus dialogues; {a.folds}-fold gate ...", flush=True)
    base, cand = cross_validate(D, [], params, a.folds), cross_validate(D, extra, params, a.folds)
    for k in ("scam_flagged", "before", "benign_warn", "benign_scam"):
        total = {"scam_flagged": "scam_total", "before": "comp_total"}.get(k, "benign_total")
        print(f"  {k:13s} corpus only {base[k]:5d}/{base[total]}   with feedback {cand[k]:5d}/{cand[total]}")
    corpus = Dt.train_rows(D); new = fit(corpus + extra)
    had, has = accuracy(B["model"], extra), accuracy(new, extra)
    print(f"  stored feedback answered correctly: current model {had:.0%} -> candidate {has:.0%}")
    why = gate(base, cand, gained=has > had)
    if why: print("REJECTED:", "; ".join(why)); sys.exit(2)
    print("gate passed")
    if a.out:
        if os.path.exists(a.out): bak = f"{a.out}.bak-{time.strftime('%Y%m%d-%H%M%S')}"; shutil.copy2(a.out, bak); print("previous model kept as", bak)
        replay = ReplayMemory.from_rows(corpus, keep=4000, seed=0).to_dict()   # the gate's anchor set stays corpus-only
        joblib.dump({"model": new, "fusion": B["fusion"], "replay": replay}, a.out); print("promoted ->", a.out)


def selftest():
    """gate logic + label conversion + reading both stores, without the corpus"""
    import tempfile
    ok = dict(scam_flagged=100, scam_total=100, benign_warn=5, benign_scam=0, benign_total=100, before=80, comp_total=100)
    assert gate(ok, ok) == [] and gate(ok, dict(ok, benign_warn=4)) == [] and gate(ok, dict(ok, benign_warn=6)) == []     # within the allowance when the feedback is answered better
    assert gate(ok, ok, gained=False) == [] and gate(ok, dict(ok, benign_warn=6), gained=False)                            # no gain: not even slightly worse
    assert gate(ok, dict(ok, benign_warn=9)) and gate(ok, dict(ok, scam_flagged=90)) and gate(ok, dict(ok, benign_scam=2)) and gate(ok, dict(ok, before=70))
    with tempfile.TemporaryDirectory() as d:
        json.dump([dict(t="a b", tr="a b", r=3), dict(t="c d", tr="c d", r=0)], open(os.path.join(d, "kb_live.json"), "w"))
        os.makedirs(os.path.join(d, "online"))
        y, m = [1, 0] + [0] * 7, [True, False] + [False] * 6 + [True]
        joblib.dump(dict(feedback_rows=[dict(t="a b", tr="a b", y=y, m=m, s=1, call="z")]), os.path.join(d, "online", "state.joblib"))
        rows = stored_feedback(d)
        assert len(rows) == 2 and {r["call"] for r in rows} == {"z", "kb"}, rows

        class Stub:
            def predict(self, t): return None, None, np.tile([0.9] + [0.1] * 6, (len(t), 1))
        s = {x["x"]: x for x in to_samples(rows, Stub(), repeat=1)}
        assert s["a b"]["risk"] == 2 and s["a b"]["ints"] == [1, 0, 0, 0, 0, 0, 0], s["a b"]      # unconfirmed tactic 1 from the model, tactic 7 confirmed absent
        assert s["c d"]["risk"] == 0 and s["c d"]["ints"] == [0] * 7 and s["c d"]["hard"]           # a false alarm is benign for every head
    print("retrain_from_feedback selftest ok")


if __name__ == "__main__":
    main()
