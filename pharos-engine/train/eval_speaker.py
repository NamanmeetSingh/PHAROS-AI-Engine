"""Does a neural speaker embedding label who is speaking better than the hand-made spectral labeller (pharos.diarize)?  On the one real two-party cellular call that has
exact ground truth (the app recorded the other party and the user as separate channels): mix them, run each labeller online in 5 s chunks on the MIXED audio, and score the
labels against the channel that was really active.
    python train/eval_speaker.py [--call-dir <Capstone/PHAROS/build>]
Score = share of single-speaker speech frames (10 ms; frames where both parties talk or neither does are ignored) that received the right speaker, with the best mapping of
the labeller's anonymous ids to {other party, user}; a frame the labeller left unlabelled counts as wrong. Baseline = always the more frequent speaker.
It is ONE call (64 s): a proof of the approach, not a benchmark. The handoff detector must stay silent on it (two real people, no swap)."""
import argparse, hashlib, itertools, os, sys
import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from pharos.diarize import Diarizer
from pharos.speaker import SpeakerEmbedder, SpeakerTracker
from pharos import vad

SR, HOP = 16000, 160
DEFAULT = os.path.join(HERE, "..", "..", "..", "Capstone", "PHAROS", "build")


def load(p):
    sr, x = wavfile.read(p); assert sr == SR
    return (x.astype(np.float32) / 32768.0) if x.dtype == np.int16 else x.astype(np.float32)


def frames_from(segs, n_frames):
    f = np.zeros(n_frames, bool)
    for a, b in segs: f[a // HOP:b // HOP] = True
    return f


def score(labels, truth):
    """labels: (n,) int, -1 = unlabelled; truth: (n,) int in {0,1}, -1 = ignore. best mapping of ids -> truth classes"""
    m = truth >= 0; ids = sorted(set(labels[m]) - {-1})
    best = 0.0
    for mapping in itertools.product((0, 1), repeat=len(ids)):
        mp = dict(zip(ids, mapping)); pred = np.array([mp.get(l, -2) for l in labels[m]])
        best = max(best, float((pred == truth[m]).mean()))
    return best


class CachedEmbedder:
    def __init__(self, inner): self.inner, self.c = inner, {}
    def embed(self, pcm):
        k = hashlib.md5(np.asarray(pcm, np.float32).tobytes()).hexdigest()
        if k not in self.c: self.c[k] = self.inner.embed(pcm)
        return self.c[k]


def run_online(make, mixed, chunk_s=5.0):
    """-> (labels as EMITTED when each segment arrived, labels after the last update (the re-clustered history, SpeakerTracker only), the tracker)"""
    lab = np.full(len(mixed) // HOP, -1, int); fin = lab.copy(); tr = make(); step = int(chunk_s * SR); spans = []
    for s in range(0, len(mixed), step):
        for seg in (tr.segments(mixed[s:s + step], s / SR) if hasattr(tr, "segments") else tr.update(mixed[s:s + step], s / SR)):
            seg = seg if isinstance(seg, dict) else dict(start=seg[0], end=seg[1], speaker=seg[2])
            a, b = int(seg["start"] * SR) // HOP, int(seg["end"] * SR) // HOP; lab[a:b] = seg["speaker"]; spans.append((a, b))
    if hasattr(tr, "lab"):
        for (a, b), l in zip(spans, tr.lab): fin[a:b] = l
    return lab, fin, tr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--call-dir", default=DEFAULT); a = ap.parse_args()
    remote, local = load(os.path.join(a.call_dir, "call_remote_other_party.wav")), load(os.path.join(a.call_dir, "call_local_you.wav"))
    n = min(len(remote), len(local)); remote, local = remote[:n], local[:n]; mixed = np.clip(remote + local, -1, 1)
    nf = n // HOP
    R, L = frames_from(vad.segments(remote), nf), frames_from(vad.segments(local), nf)
    truth = np.full(nf, -1, int); truth[R & ~L] = 0; truth[L & ~R] = 1
    only = truth >= 0
    print(f"call {n / SR:.0f} s | other party speaks alone {np.mean(truth[only] == 0):.0%} of single-speaker speech ({only.sum() / 100:.0f} s), user {np.mean(truth[only] == 1):.0%}; overlap {np.mean(R & L):.1%}")
    print(f"baseline (always the more frequent speaker): {max(np.mean(truth[only] == 0), np.mean(truth[only] == 1)):.3f}")
    lab, _, _ = run_online(lambda: Diarizer(), mixed)
    print(f"{'hand-made spectral labeller (pharos.diarize)':58s} accuracy {score(lab, truth):.3f}   coverage {np.mean(lab[only] >= 0):.2f}")
    emb = CachedEmbedder(SpeakerEmbedder())
    lab, fin, tr = run_online(lambda: SpeakerTracker(emb), mixed)
    print(f"{'WavLM-SV + re-clustering, labels as emitted online':58s} accuracy {score(lab, truth):.3f}   coverage {np.mean(lab[only] >= 0):.2f}   speakers {tr.n_speakers}   handoff events {len(tr.events)}")
    print(f"{'WavLM-SV + re-clustering, final labels of the whole call':58s} accuracy {score(fin, truth):.3f}")
    # accuracy as a function of how much of the call has been heard (labels emitted up to that time)
    for upto in (15, 30, 45, 64):
        m = np.zeros(len(truth), bool); m[:upto * 100] = True; t2 = np.where(m, truth, -1)
        print(f"   first {upto:2d} s: emitted-label accuracy {score(lab, t2):.3f}" if (t2 >= 0).sum() > 100 else "", end="\n" if (t2 >= 0).sum() > 100 else "")
    # separability of the embeddings themselves: same-speaker vs different-speaker segment similarity (independent of any threshold)
    segs = []
    for s in range(0, n, int(5 * SR)):
        for a_, b_ in vad.segments(mixed[s:s + int(5 * SR)]):
            g = slice(s + a_, s + b_); fr = slice(g.start // HOP, g.stop // HOP)
            if g.stop - g.start >= int(0.8 * SR) and (truth[fr] >= 0).mean() > 0.8: segs.append((emb.embed(mixed[g]), int(np.round(np.mean(truth[fr][truth[fr] >= 0])))))
    E = np.stack([e for e, _ in segs]); y = np.array([c for _, c in segs]); S = E @ E.T; iu = np.triu_indices(len(y), 1)
    same, diff = S[iu][y[iu[0]] == y[iu[1]]], S[iu][y[iu[0]] != y[iu[1]]]
    from sklearn.metrics import roc_auc_score
    print(f"embedding separability over {len(y)} clean segments: same-speaker cos {same.mean():.3f} (sd {same.std():.3f}), different-speaker cos {diff.mean():.3f} (sd {diff.std():.3f}), AUC {roc_auc_score(np.r_[np.ones(len(same)), np.zeros(len(diff))], np.r_[same, diff]):.3f}")
    for c, nm in ((0, "other party"), (1, "user")):
        r = E[y == c]; cen = r.mean(0); print(f"  d-vector variance of the {nm}: {np.mean(((r - cen) ** 2).sum(1)):.4f} ({(y == c).sum()} segments)")


if __name__ == "__main__":
    main()
