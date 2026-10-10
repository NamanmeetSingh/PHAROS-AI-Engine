"""Phase 2a, acoustic urgency: does the caller sound more pressured than they did earlier in the same call?

The old Model 3 (RAVDESS emotions, XGBoost) does not transfer to narrowband phone speech, and there is no labelled
call-prosody data, so nothing here is trained. Urgency is measured against the speaker's OWN baseline (the first
speech chunks of the call): faster syllable rate, higher pitch, louder. That removes most speaker, accent and codec
differences. It is weak evidence: it only nudges a call that the text already finds suspicious (see Fusion.urg_boost).

    u = Urgency(); u.update(pcm_float32_16k) -> (0..1, reason or "")      one Urgency per call and channel
Constants (30 % faster, 3 semitones, 6 dB = full urgency) are calibration knobs, not fitted values."""
import numpy as np
from scipy.signal import find_peaks

SR, FRAME, HOP = 16000, 400, 160           # 25 ms frames every 10 ms
_WIN = np.hanning(FRAME).astype(np.float32)
_LAG = (SR // 400, SR // 70)               # pitch search 70-400 Hz


def features(pcm):
    """-> dict(rate syllable-peaks/s, f0 semitones re 100 Hz, db) of the speech in the chunk, or None if under 1.2 s of speech."""
    x = np.asarray(pcm, np.float32)
    if len(x) < FRAME * 3: return None
    n = 1 + (len(x) - FRAME) // HOP
    fr = x[np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]] * _WIN
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
    sp = e > max(e.max() - 30, -62)         # speech frames: within 30 dB of the loudest, above the noise floor
    if sp.sum() < 120: return None
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr[sp], 1024)) ** 2)[:, : _LAG[1] + 1]
    ac = ac / (ac[:, :1] + 1e-9)
    lag = ac[:, _LAG[0]:].argmax(1) + _LAG[0]
    voiced = ac[np.arange(len(lag)), lag] > 0.35
    f0 = 12 * np.log2(SR / lag[voiced] / 100.0) if voiced.sum() >= 30 else None
    env = np.convolve(e, np.ones(4) / 4, "same")
    peaks, _ = find_peaks(env, prominence=4.0, distance=12)
    return dict(rate=float(np.sum(sp[peaks])) / (sp.sum() * HOP / SR), f0=None if f0 is None else float(np.median(f0)), db=float(e[sp].mean()))


class Urgency:
    def __init__(self, warm=2, smooth=0.5):
        self.warm, self.smooth, self.base, self.u = warm, smooth, [], 0.0

    def update(self, pcm):
        f = features(pcm)
        if f is None: return self.u, ""                     # silence / too little speech: keep the last value
        if len(self.base) < self.warm:
            self.base.append(f); return 0.0, ""             # the caller's own normal: urgency starts at 0
        b = {k: np.median([x[k] for x in self.base if x[k] is not None] or [np.nan]) for k in f}
        parts = {"faster": (f["rate"] / b["rate"] - 1) / 0.30 if b["rate"] > 0 else 0.0,
                 "higher-pitched": (f["f0"] - b["f0"]) / 3.0 if f["f0"] is not None and b["f0"] == b["f0"] else 0.0,
                 "louder": (f["db"] - b["db"]) / 6.0}
        parts = {k: float(np.clip(v, 0, 1)) for k, v in parts.items()}
        u = 0.4 * parts["faster"] + 0.3 * parts["higher-pitched"] + 0.3 * parts["louder"]
        self.u = self.smooth * self.u + (1 - self.smooth) * u
        top = [k for k, v in parts.items() if v >= 0.5]
        return self.u, ("the caller's voice got " + ", ".join(top) + " than earlier in the call" if self.u >= 0.5 and top else "")


def _synth(f0, syl, db, secs=5.0, seed=0):
    """Speech-like test signal: harmonic buzz with syllable-rate amplitude bursts."""
    r = np.random.default_rng(seed); t = np.arange(int(secs * SR)) / SR
    src = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 12))
    env = np.clip(np.sin(np.pi * syl * t), 0, None) ** 2
    x = src * env
    return (x / np.abs(x).max() * 10 ** (db / 20) * 1.4 + r.normal(0, 1e-4, len(t))).astype(np.float32)


def selftest():
    calm = [_synth(120, 3.5, -26, seed=i) for i in range(4)]
    f = features(calm[0]); assert f and 2.5 < f["rate"] < 4.5 and 110 < 100 * 2 ** (f["f0"] / 12) < 130, f
    u = Urgency(); [u.update(c) for c in calm[:2]]
    steady = u.update(calm[2])[0]
    assert steady < 0.1, steady                                      # same as before -> no urgency
    for _ in range(3): hot, why = u.update(_synth(150, 5.2, -19))
    assert hot > 0.6 and "faster" in why, (hot, why)                # faster + higher + louder -> urgent, and says why
    assert Urgency().update(np.zeros(SR * 3, np.float32)) == (0.0, "")  # silence is neutral
    print("prosody selftest ok", round(steady, 2), round(hot, 2), why)


if __name__ == "__main__":
    selftest()
