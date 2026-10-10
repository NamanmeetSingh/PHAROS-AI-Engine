"""Phase 2b ASR. Bake-off on phone-codec (AMR-NB) speech, T4 GPU, WER% (hi / pa / en) and seconds per 5 s chunk:
    whisper small 72/99/20 0.2-0.4 s | large-v3 30/80/10 0.4-1.4 s | AI4Bharat IndicConformer 11/26/- 0.04 s
so: Whisper for English, IndicConformer for Hindi/Punjabi, routed per call by a language tracker (class Hybrid).
Silent chunks are skipped (the app's VOICE_UPLINK is digital zeros while the user is quiet)."""
import hashlib, json, os, time
import numpy as np


class Cached:
    """Disk cache around any ASR callable, keyed by the audio bytes. Lets NLP/fusion experiments re-run without
    re-transcribing; `last_ms` keeps the ORIGINAL ASR time so latency numbers stay honest."""
    def __init__(self, asr, path):
        self.asr, self.path, self.last_ms, self.new = asr, path, 0.0, 0
        self.d = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}

    def __call__(self, pcm, state=None):
        k = hashlib.md5(pcm.tobytes()).hexdigest()
        if k not in self.d:
            t0 = time.perf_counter(); r = self.asr(pcm, state) if state is not None else self.asr(pcm)
            self.d[k] = [*r, (time.perf_counter() - t0) * 1000]; self.new += 1
            if self.new % 5 == 0: self.save()
        *r, self.last_ms = self.d[k]
        return tuple(r)

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        json.dump(self.d, open(self.path, "w", encoding="utf-8"), ensure_ascii=False)


def _silent(pcm):
    return len(pcm) < 1600 or float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) < 1e-3  # < 100 ms or ~ -60 dBFS


class Transcriber:
    """faster-whisper. __call__ -> (text, language, prob); `last_probs` keeps the full language distribution."""
    def __init__(self, model="small", device="cpu", compute="int8", language=None):
        from faster_whisper import WhisperModel
        self.m, self.language, self.last_probs = WhisperModel(model, device=device, compute_type=compute), language, {}

    def __call__(self, pcm, state=None):
        self.last_probs = {}
        if _silent(pcm): return "", None, 0.0
        segs, info = self.m.transcribe(pcm, language=self.language, beam_size=1, vad_filter=True,
                                       condition_on_previous_text=False, temperature=0.0)
        keep = [s.text.strip() for s in segs if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
        self.last_probs = dict(getattr(info, "all_language_probs", None) or [(info.language, info.language_probability)])
        return " ".join(keep).strip(), info.language, info.language_probability


class IndicASR:
    """AI4Bharat IndicConformer 600M multilingual (CTC; ONNX inside). The repo is GATED on Hugging Face: accept the
    licence on the model page and `huggingface_hub.login()` once. Its loader re-downloads by repo id, so the first
    run downloads to PHAROS_INDIC_DIR and patches that one line to use the local folder (what the Colab run needed)."""
    REPO = "ai4bharat/indic-conformer-600m-multilingual"

    def __init__(self, device="cuda", path=None):
        from transformers import AutoModel
        path = path or os.environ.get("PHAROS_INDIC_DIR", "indic-model")
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download
            snapshot_download(self.REPO, local_dir=path)
        f, old = os.path.join(path, "model_onnx.py"), "loc = snapshot_download(repo_id=pretrained_model_name_or_path, token=token)"
        s = open(f, encoding="utf-8").read()
        if old in s: open(f, "w", encoding="utf-8").write(s.replace(old, "loc = pretrained_model_name_or_path"))
        self.dev = device
        self.m = AutoModel.from_pretrained(path, trust_remote_code=True).to(device).eval()

    def __call__(self, pcm, lang):
        import torch
        with torch.no_grad(): return str(self.m(torch.from_numpy(pcm)[None].to(self.dev), lang, "ctc")).strip()


class Hybrid:
    """Whisper on every chunk (English + language detection); when the call sounds Hindi/Punjabi the Indic model also
    runs and its text becomes the main stream. Both texts are returned as separate streams {name: text} because a
    Hinglish call mixes English (Whisper's strength) and Indic speech, and the engine scores each stream.
    Per-call language state lives in `state` (a dict owned by the Engine's call)."""
    MAP = {"en": "en", "hi": "hi", "ur": "hi", "pa": "pa"}   # Whisper often hears phone Hindi/Punjabi as ur

    def __init__(self, whisper, indic=None):
        self.w, self.i = whisper, indic

    @staticmethod
    def _arabic(t):
        """Whisper writes phone Hindi/Punjabi as Urdu (Arabic script): useless downstream, so that text is dropped."""
        return len(t) > 0 and sum(0x600 <= ord(c) <= 0x6FF for c in t) > 0.3 * len(t)

    def __call__(self, pcm, state):
        wt, wl, wp = self.w(pcm)
        if not wt and not state.get("lp"): return {"w": ""}, wl, wp
        if wt:
            lp = state.setdefault("lp", {})
            for k in lp: lp[k] *= 0.9                               # recent chunks count more
            for lang, p in (self.w.last_probs or {wl: wp}).items():
                lp[self.MAP.get(lang, "other")] = lp.get(self.MAP.get(lang, "other"), 0.0) + p
        keep = "" if self._arabic(wt) else wt                       # Urdu-script output is dropped, the language vote above still counts
        lp = state.get("lp", {})
        call_lang = max(lp, key=lp.get) if lp else "en"
        if self.i is None or call_lang in ("en", "other") or not wt: return {"w": keep}, call_lang, wp
        return {"i": self.i(pcm, call_lang), "w": keep}, call_lang, wp


def selftest():
    class W:  # stand-in for Whisper: fixed language distribution
        def __init__(self, probs, text="x"): self.last_probs, self.text = probs, text
        def __call__(self, pcm): return self.text, max(self.last_probs, key=self.last_probs.get), max(self.last_probs.values())
    class I:
        def __call__(self, pcm, lang): return "indic-" + lang
    pcm = np.zeros(8000, dtype=np.float32)
    h, st = Hybrid(W({"en": 0.9, "hi": 0.05}), I()), {}
    assert h(pcm, st)[0] == {"w": "x"}                                   # English: Whisper only
    h, st = Hybrid(W({"ur": 0.6, "hi": 0.2, "en": 0.1}), I()), {}
    assert h(pcm, st)[0] == {"i": "indic-hi", "w": "x"}                  # Whisper hears Urdu on phone Hindi -> Indic 'hi'
    h, st = Hybrid(W({"pa": 0.7, "hi": 0.1}), I()), {}
    assert h(pcm, st)[0]["i"] == "indic-pa"                              # Punjabi -> Indic 'pa'
    assert Hybrid(W({"hi": 0.9}), None)(pcm, {})[0] == {"w": "x"}        # no Indic model loaded -> Whisper only
    h = Hybrid(W({"ur": 0.8, "hi": 0.1}, text="میں نے تو پچھلے مہینے"), I())
    assert h(pcm, {})[0] == {"i": "indic-hi", "w": ""}                   # Urdu-script Whisper text never reaches the NLP
    print("asr selftest ok")


if __name__ == "__main__":
    selftest()
