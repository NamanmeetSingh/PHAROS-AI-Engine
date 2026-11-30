"""Does eGeMAPS-based speaker-relative urgency separate the scam calls from the genuine ones among the team's 10 real recordings?  (mixed channel, 5 s chunks)
    python train/eval_egemaps.py [--save-prior models/egemaps_prior.json]
The within-call spread used as the scale floor is estimated LEAVE-ONE-CALL-OUT for the evaluation (a call never sees its own spread). Reported next to the older hand-made
prosody measure (pharos.prosody). With 7 scam and 3 genuine calls an AUC is a sanity check, not evidence: the claim tested is only 'does it separate at all'."""
import argparse, csv, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from pharos.egemaps import Egemaps, EgemapsUrgency
from pharos.prosody import Urgency
REC = os.path.join(HERE, "..", "..", "Recordings")
SR = 16000


def load(path):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32)


def auc(pos, neg):
    s = [(p > n) + 0.5 * (p == n) for p in pos for n in neg]; return float(np.mean(s)) if s else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--save-prior"); a = ap.parse_args()
    ex = Egemaps(); calls = []
    for r in csv.DictReader(open(os.path.join(REC, "labels.csv"), encoding="utf-8-sig")):
        x = load(os.path.join(REC, r["file"])); chunks = [x[i:i + 5 * SR] for i in range(0, len(x) - 3 * SR, 5 * SR)]
        calls.append(dict(id=r["id"], label=r["label (scam | non_scam)"], chunks=chunks, F=[ex(c) for c in chunks]))
        print(f"{r['id']} {calls[-1]['label']:9s} {len(chunks)} chunks, {sum(f is not None for f in calls[-1]['F'])} with speech", flush=True)
    def spread(skip=None):
        sds = [np.std(np.stack([f for f in c["F"] if f is not None]), axis=0) for c in calls if c["id"] != skip and sum(f is not None for f in c["F"]) >= 4]
        return np.mean(sds, axis=0)
    if a.save_prior:
        json.dump(dict(within_call_sd=spread().tolist(), names=ex.names, calls=len(calls)), open(a.save_prior, "w")); print("prior ->", a.save_prior)
    print(f"\n{'call':5s} {'label':9s} {'eGeMAPS mean u':>15s} {'max u':>7s} | {'old prosody mean u':>19s} {'max u':>7s}")
    res = {}
    for c in calls:
        eu, pu = EgemapsUrgency(ex, spread(c["id"])), Urgency(); ue, up = [], []
        for ch, f in zip(c["chunks"], c["F"]):
            if f is None: continue
            # feed the stored features so opensmile is not run twice
            eu.ex = type("S", (), {"names": ex.names, "__call__": lambda self, pcm, f=f: f})(); ue.append(eu.update(ch)[0]); up.append(pu.update(ch)[0])
        res[c["id"]] = (c["label"], np.mean(ue[3:]) if len(ue) > 3 else float("nan"), np.max(ue) if ue else float("nan"), np.mean(up[3:]) if len(up) > 3 else float("nan"), np.max(up) if up else float("nan"))
        print(f"{c['id']:5s} {c['label']:9s} {res[c['id']][1]:15.3f} {res[c['id']][2]:7.3f} | {res[c['id']][3]:19.3f} {res[c['id']][4]:7.3f}")
    sc = [v for v in res.values() if v[0] == "scam"]; be = [v for v in res.values() if v[0] != "scam"]
    for nm, k in (("eGeMAPS mean u", 1), ("eGeMAPS max u", 2), ("old prosody mean u", 3), ("old prosody max u", 4)):
        print(f"AUC scam vs genuine, {nm:20s}: {auc([v[k] for v in sc], [v[k] for v in be]):.2f}   (scam mean {np.nanmean([v[k] for v in sc]):.3f}, genuine mean {np.nanmean([v[k] for v in be]):.3f}; 7 vs 3 calls)")


if __name__ == "__main__":
    main()
