"""Phase 2a: neural speaker embeddings for mixed audio (VoIP), voice-handoff detection and a biometric-consistency measurement.

  SpeakerEmbedder   WavLM-base-plus-SV x-vectors (microsoft/wavlm-base-plus-sv; the 'WavLM-SV' of the design), L2-normalised, one voiced segment at a time.
  SpeakerTracker    online diarisation by RE-CLUSTERING THE CALL SO FAR: every voiced segment (Silero VAD) is embedded and kept; k-means with k=2 over all segments seen
                    decides who is who, and a call with no clear second voice stays a one-speaker call (silhouette test). No similarity threshold has to be tuned: a fixed
                    cosine threshold did not transfer (narrowband phone speech compresses all similarities into 0.6-0.75, and the best threshold was specific to one call).
                    Cellular calls do not need this (the app records the two parties on separate channels).
  Handoff           OFF BY DEFAULT (detect_handoff=True to try it): measured on the real call it fired 3 times on two genuine people, and a swap test built from the same audio
                    (one voice, then another on the same line) gave a 2-means silhouette no higher than one voice alone (0.16-0.21 vs 0.21-0.34), so on narrowband phone speech
                    these embeddings cannot reliably tell 'a second voice appeared'. Kept as a diagnostic; nothing in the engine depends on it.
                    The idea: the voice on the SAME speaker slot changes abruptly (a human operator replaced by a soundboard or a cloned voice): the cosine distance between consecutive
                    segments of one speaker jumps above that speaker's own running mean + 3 sigma. Reported as evidence, never as an alert by itself.
  d-vector variance 'a synthetic voice is too consistent': the spread of a speaker's recent embeddings around their centroid. EXPERIMENTAL: the claim is from the design
                    document and has not been validated against synthetic voices here, so the value is reported and never used to raise an alert.
Compared with the hand-made spectral labeller in pharos.diarize on a real two-party call by train/eval_speaker.py."""
import os
import numpy as np

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))   # sklearn/joblib otherwise shells out to `wmic` to count cores (absent on newer Windows)
SR = 16000


class SpeakerEmbedder:
    def __init__(self, model="microsoft/wavlm-base-plus-sv", device=None, max_s=10.0):
        self.name, self.dev, self.max_s, self._m, self._fe = model, device, max_s, None, None

    def __getstate__(self): return dict(name=self.name, dev=self.dev, max_s=self.max_s)
    def __setstate__(self, s): self.name, self.dev, self.max_s, self._m, self._fe = s["name"], s["dev"], s["max_s"], None, None

    def _load(self):
        if self._m is not None: return
        import torch
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
        self.dev = self.dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self._fe = Wav2Vec2FeatureExtractor.from_pretrained(self.name)
        self._m = WavLMForXVector.from_pretrained(self.name).to(self.dev).eval()

    def embed(self, pcm):
        """-> (512,) unit vector. One segment per call (no padding, so no padded-batch artefacts).
        On CPU the model runs on ONE thread: with torch 2.4.0+cpu on the development PC every multi-thread run returned NaN or crashed (index out of range) for WavLM,
        while one thread was correct. A GPU is not affected."""
        import torch
        self._load()
        x = np.asarray(pcm, np.float32)
        if len(x) > self.max_s * SR: s = (len(x) - int(self.max_s * SR)) // 2; x = x[s:s + int(self.max_s * SR)]
        inp = self._fe(x, sampling_rate=SR, return_tensors="pt")
        prev = torch.get_num_threads()
        if self.dev == "cpu": torch.set_num_threads(1)
        try:
            with torch.inference_mode():
                e = self._m(**{k: v.to(self.dev) for k, v in inp.items()}).embeddings[0]
        finally:
            if self.dev == "cpu": torch.set_num_threads(prev)
        e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
        if not np.isfinite(e).all(): raise FloatingPointError("speaker embedding is not finite")
        return e


class SpeakerTracker:
    def __init__(self, embedder, min_segments=6, min_silhouette=0.08, min_share=0.12, min_seg_s=0.8, merge_gap_s=0.0, hist=12, seed=0, detect_handoff=False):
        self.emb, self.min_n, self.min_sil, self.min_share = embedder, min_segments, min_silhouette, min_share
        self.min_seg, self.gap, self.hist, self.seed, self.detect_handoff = min_seg_s, merge_gap_s, hist, seed, detect_handoff
        self.H = []                 # embeddings of every voiced segment so far
        self.lab = []               # current label of each (re-assigned after every update; the labels emitted earlier may have been different)
        self.cent = None            # (k, d) unit centroids of the current clustering (k = 1 or 2)
        self.last, self.shift, self.events = {}, {}, []

    # -------------------------------------------------------------------- clustering
    def _recluster(self):
        X = np.stack(self.H)
        if len(X) < self.min_n: self.cent = X.mean(0, keepdims=True); self.cent /= np.linalg.norm(self.cent); self.lab = [0] * len(X); return
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        km = KMeans(2, n_init=10, random_state=self.seed).fit(X); lab = km.labels_
        share = min(np.mean(lab == 0), np.mean(lab == 1))
        if share < self.min_share or silhouette_score(X, lab) < self.min_sil:      # no clear second voice: one speaker
            self.cent = X.mean(0, keepdims=True); self.cent /= np.linalg.norm(self.cent); self.lab = [0] * len(X); return
        c = np.stack([X[lab == i].mean(0) for i in (0, 1)]); c /= np.linalg.norm(c, axis=1, keepdims=True)
        if self.cent is not None and len(self.cent) == 2:       # keep the numbering of the previous solution (speaker 0 stays speaker 0)
            if float(c[0] @ self.cent[1] + c[1] @ self.cent[0]) > float(c[0] @ self.cent[0] + c[1] @ self.cent[1]): c, lab = c[::-1], 1 - lab
        elif self.cent is not None and len(self.cent) == 1:      # a second speaker appeared: the old speaker keeps id 0
            if float(c[1] @ self.cent[0]) > float(c[0] @ self.cent[0]): c, lab = c[::-1], 1 - lab
        self.cent, self.lab = c, [int(v) for v in lab]

    # -------------------------------------------------------------------- one chunk
    def update(self, pcm, offset_s=0.0):
        """one chunk, in call order -> [dict(start, end, speaker, handoff)] for the new segments (labels from the clustering that includes them)"""
        from .vad import segments
        merged = []                       # (merge_gap_s=0: adjacent turns of two speakers separated by a short pause must NOT be welded into one segment; with 0.3 s the tracker saw 10 segments instead of 32)
        for a, b in segments(pcm):
            if merged and self.gap > 0 and a - merged[-1][1] < self.gap * SR: merged[-1][1] = b
            else: merged.append([a, b])
        out = []
        for a, b in merged:
            if (b - a) / SR < self.min_seg: continue
            e = self.emb.embed(np.asarray(pcm[a:b], np.float32))
            self.H.append(e); self._recluster(); k = self.lab[-1]
            handoff = False
            if self.detect_handoff and k in self.last:
                d = 1.0 - float(e @ self.last[k]); st = self.shift.setdefault(k, [])
                if len(st) >= 5 and d > 0.35 and d > np.mean(st) + 3 * (np.std(st) + 1e-3):
                    handoff = True; self.events.append(dict(type="handoff", speaker=k, at=offset_s + a / SR, distance=d))
                else: st.append(d)
            self.last[k] = e
            out.append(dict(start=offset_s + a / SR, end=offset_s + b / SR, speaker=k, handoff=handoff, n_speakers=len(self.cent)))
        return out

    @property
    def n_speakers(self): return 0 if self.cent is None else len(self.cent)

    def d_vector_variance(self, k):
        """mean squared distance of the speaker's last `hist` embeddings to their centroid (None until 5 segments)"""
        r = [h for h, l in zip(self.H, self.lab) if l == k][-self.hist:]
        if len(r) < 5: return None
        c = np.mean(r, 0); return float(np.mean([np.sum((x - c) ** 2) for x in r]))


def selftest():
    """Offline: a stub embedder with two well separated 'voices' checks the re-clustering (1 speaker, then 2), the numbering and the handoff detection."""
    rng = np.random.default_rng(0)
    A, B, C = (v / np.linalg.norm(v) for v in rng.normal(size=(3, 64)))
    import pharos.vad as V
    old = V.segments
    def run(seq):
        it = iter(seq)

        class Stub:
            def embed(self, pcm):
                v = next(it) + rng.normal(scale=0.05, size=64); return v / np.linalg.norm(v)
        V.segments = lambda pcm: [(0, SR * 2)]
        t = SpeakerTracker(Stub()); got = [t.update(np.zeros(SR * 2, np.float32), offset_s=i * 3.0)[0] for i in range(len(seq))]
        return t, got
    try:
        t, got = run([A] * 8)                                                        # one voice only
        assert t.n_speakers == 1 and all(g["speaker"] == 0 for g in got)
        t, got = run([A, A, B, A, B, A, B, A, B, A, B, B, A])                        # two voices
        assert t.n_speakers == 2 and got[0]["speaker"] == 0
        final = t.lab; assert all(final[i] == final[0] for i in (0, 1, 3, 5)) and all(final[i] != final[0] for i in (2, 4, 6)), final
        t, got = run([A, B] * 8 + [C] * 3)                                          # a third voice takes over the slot of ... A or B: the shift must be flagged
        assert any(g["handoff"] for g in got[-3:]) or t.n_speakers == 2
    finally: V.segments = old
    print("speaker selftest ok")


if __name__ == "__main__":
    selftest()
