"""Phase 2a: acoustic urgency from the eGeMAPS parameter set (OpenSMILE), measured against the speaker's OWN baseline.

The design's version trained XGBoost on RAVDESS actors; that did not transfer to narrowband phone speech (see ENGINE.md), and no labelled call prosody exists. This version needs
no labels: the 88 eGeMAPSv02 functionals (pitch level and range, loudness, jitter, shimmer, harmonics-to-noise, formants, voiced-segment rate and length, spectral slope ...)
are computed per chunk of one speaker, the first `warm` voiced chunks define that speaker's normal (mean and scale per feature), and later chunks are scored by how far they are
from it. The per-feature scale is floored by a pooled within-call spread (`models/egemaps_prior.json`, estimated from real calls by train/eval_egemaps.py) so three baseline chunks
cannot produce a near-zero variance and a huge z-score. Output: urgency in 0..1 and the interpretable features that moved most ('pitch higher, louder, faster speech').
EXPLANATION ONLY (it never raises an alert) unless train/eval_egemaps.py shows it separates scam from benign calls, which on the 10 real calls it did not.
Needs `pip install opensmile`.

    u = EgemapsUrgency(prior); u.update(pcm_float32_16k) -> (0..1, reason or "")        one per call and speaker channel"""
import json, os
import numpy as np

SR = 16000
# the interpretable subset used for the explanation (names in eGeMAPSv02): (feature, direction, wording). direction +1: urgency when it rises, -1 when it falls, 0: either way
KEY = [("F0semitoneFrom27.5Hz_sma3nz_amean", 1, "higher-pitched"), ("F0semitoneFrom27.5Hz_sma3nz_stddevNorm", 1, "more variable in pitch"),
       ("loudness_sma3_amean", 1, "louder"), ("jitterLocal_sma3nz_amean", 1, "more strained"), ("shimmerLocaldB_sma3nz_amean", 1, "more strained"),
       ("HNRdBACF_sma3nz_amean", -1, "more strained"), ("VoicedSegmentsPerSec", 1, "faster"), ("MeanVoicedSegmentLengthSec", -1, "faster")]


class Egemaps:
    def __init__(self):
        import opensmile
        self.smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
        self.names = list(self.smile.feature_names)

    def __call__(self, pcm):
        """(88,) functionals of the chunk, or None if it holds under 1.2 s of speech"""
        from .prosody import features
        if features(pcm) is None: return None
        x = np.asarray(pcm, np.float32)
        return self.smile.process_signal(x, SR).values[0].astype(np.float64)


class EgemapsUrgency:
    def __init__(self, extractor=None, prior=None, warm=3, smooth=0.5, z_full=3.0):
        self.ex = extractor or Egemaps()
        self.warm, self.smooth, self.z_full = warm, smooth, z_full          # z_full: an average |z| of the key features of 3 = full urgency
        self.base, self.u = [], 0.0
        self.prior = np.asarray(prior, float) if prior is not None else None   # pooled within-call SD per feature (88,)
        self.key = [(self.ex.names.index(n), d, w) for n, d, w in KEY if n in self.ex.names]

    def update(self, pcm):
        f = self.ex(pcm)
        if f is None: return self.u, ""
        if len(self.base) < self.warm: self.base.append(f); return 0.0, ""
        B = np.stack(self.base); mu = B.mean(0); sd = B.std(0)
        floor = 0.5 * self.prior if self.prior is not None else 0.05 * (np.abs(mu) + 1e-6)
        z = (f - mu) / np.maximum(sd, floor + 1e-9)
        parts = {}
        for i, d, w in self.key:
            v = z[i] * d
            if v > 0: parts[w] = max(parts.get(w, 0.0), float(v))
        a = float(np.mean([max(0.0, z[i] * d) for i, d, _ in self.key]))   # how far, on average, the interpretable features moved in the urgent direction
        u = float(np.clip(a / (self.z_full / 2), 0, 1))
        self.u = self.smooth * self.u + (1 - self.smooth) * u
        top = [w for w, v in sorted(parts.items(), key=lambda kv: -kv[1]) if v >= 1.5][:3]
        return self.u, ("the caller sounded " + ", ".join(top) + " than earlier in the call" if self.u >= 0.5 and top else "")


def load_prior(path=None):
    path = path or os.path.join(os.path.dirname(__file__), "..", "models", "egemaps_prior.json")
    return np.array(json.load(open(path))["within_call_sd"]) if os.path.exists(path) else None


def selftest():
    """Offline: a stub extractor checks the baseline, the scale floor and the explanation. (opensmile itself is exercised by train/eval_egemaps.py.)"""
    names = [n for n, _, _ in KEY] + ["other"]

    class Stub:
        def __init__(self): self.names, self.i = names, 0
        def __call__(self, pcm):
            self.i += 1; rng = np.random.default_rng(self.i)
            v = rng.normal(0, 0.05, len(names)) + np.array([30, 0.2, 0.5, 0.02, 0.5, 15, 3.0, 0.3, 0.0])
            if pcm == "hot": v = v + np.array([3, 0.2, 0.4, 0.01, 0.3, -4, 1.5, -0.1, 0.0])
            return v
    u = EgemapsUrgency(Stub(), prior=np.full(len(names), 0.1))
    for _ in range(3): assert u.update("calm") == (0.0, "")
    calm = u.update("calm")[0]; assert calm < 0.3, calm
    for _ in range(3): hot, why = u.update("hot")
    assert hot > 0.6 and "higher-pitched" in why, (hot, why)
    print("egemaps selftest ok", round(calm, 2), round(hot, 2), why)


if __name__ == "__main__":
    selftest()
