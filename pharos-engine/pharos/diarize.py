"""Phase 2a, streaming diarization for MIXED audio (VoIP, or a phone that cannot split the call): who is speaking in each voiced stretch, online, two speakers.

On cellular calls the app already records the other party and the user as separate channels, so diarization is free there. Here nothing is downloaded or trained:
each voiced segment (Silero VAD, gaps under 0.3 s merged) is described by its long-term average spectrum (40 log-mel bands) plus its median pitch, and assigned to the
nearer of two running centroids; a second speaker is opened when a segment is far from the first. It is validated on one real two-party cellular call (see ENGINE.md),
which makes it a proof of concept, not a benchmark: 74 % of the speech time labelled correctly against a 52 % one-speaker baseline.
Splitting segments into 1-2.5 s pieces made it worse (57-68 %): hand-made spectra are too weak for short pieces. A neural speaker embedding (ECAPA, WavLM-SV) is the real fix and needs a model download.
Not used by the engine yet: cellular calls come with separate channels (the other party and the user), which is exact; this is the fallback for mixed audio.

    d = Diarizer(); d.segments(pcm_chunk) -> [(start_s, end_s, speaker 0|1)]         one Diarizer per call, chunks in order"""
import numpy as np
from scipy.signal import stft

SR, MIN_SEG_S = 16000, 0.6
_MEL = None


def _mel_bank(n_fft=512, n_mels=40, fmin=100.0, fmax=4000.0):    # narrowband: nothing above 4 kHz is worth describing
    global _MEL
    if _MEL is None:
        mel = lambda f: 2595 * np.log10(1 + f / 700)
        inv = lambda m: 700 * (10 ** (m / 2595) - 1)
        pts = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
        bins = np.floor((n_fft + 1) * pts / SR).astype(int)
        fb = np.zeros((n_mels, n_fft // 2 + 1))
        for i in range(n_mels):
            a, b, c = bins[i], bins[i + 1], bins[i + 2]
            fb[i, a:b] = (np.arange(a, b) - a) / max(1, b - a); fb[i, b:c] = (c - np.arange(b, c)) / max(1, c - b)
        _MEL = fb
    return _MEL


def describe(seg):
    """-> (41,) vector: mean log-mel spectrum of the louder frames + median pitch (semitones), or None if the segment is too short/unvoiced."""
    _, _, Z = stft(seg, SR, nperseg=512, noverlap=352, boundary=None)
    P = np.abs(Z) ** 2
    e = P.sum(0)
    keep = e > np.percentile(e, 40)                                 # louder frames only: pauses and breaths are not the voice
    if keep.sum() < 10: return None
    spec = np.log(_mel_bank() @ P[:, keep] + 1e-9).mean(1)
    spec = spec - spec.mean()                                       # shape of the spectrum, not the recording level
    from .prosody import features
    f = features(seg)
    return np.concatenate([spec, [0.0 if f is None or f["f0"] is None else f["f0"] / 3.0]])


class Diarizer:
    def __init__(self, new_speaker_dist=1.2):
        self.cent, self.n, self.tau = [], [], new_speaker_dist
        self.cnt, self.mu, self.m2 = 0, None, None

    def _z(self, v):
        var = self.m2 / max(1, self.cnt - 1) if self.cnt > 1 else np.ones_like(v)
        return (v - self.mu) / np.sqrt(var + 1e-6)

    def _seen(self, v):                                              # running mean / variance (Welford) of every segment: the scale the distances are measured in
        self.cnt += 1
        if self.cnt == 1: self.mu, self.m2 = v.copy(), np.zeros_like(v); return
        d = v - self.mu; self.mu = self.mu + d / self.cnt; self.m2 = self.m2 + d * (v - self.mu)

    def assign(self, v):
        self._seen(v)
        if not self.cent: self.cent, self.n = [v.copy()], [1]; return 0
        d = [float(np.linalg.norm(self._z(v) - self._z(c)) / np.sqrt(len(v))) for c in self.cent]
        k = int(np.argmin(d))
        if len(self.cent) == 1 and d[0] > self.tau * 0.6: self.cent.append(v.copy()); self.n.append(1); return 1   # a clearly different voice: the second speaker
        self.n[k] += 1; self.cent[k] += (v - self.cent[k]) / min(self.n[k], 20)                                  # slow-moving centroid
        return k

    def segments(self, pcm, offset_s=0.0):
        from .vad import segments
        merged = []
        for a, b in segments(pcm):
            if merged and a - merged[-1][1] < 0.3 * SR: merged[-1][1] = b
            else: merged.append([a, b])
        out = []
        for a, b in merged:
            if (b - a) / SR < MIN_SEG_S: continue
            v = describe(np.asarray(pcm[a:b], np.float32))
            if v is not None: out.append((offset_s + a / SR, offset_s + b / SR, self.assign(v)))
        return out
