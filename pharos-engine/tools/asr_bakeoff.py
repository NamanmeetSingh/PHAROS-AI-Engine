"""ASR bake-off for the phone channel: accuracy AND latency per 5 s chunk, on Hindi / Punjabi / English speech that has
been through a phone codec. Runs locally (CPU) or on a Colab GPU.

    python asr_bakeoff.py --models fw:small,fw:large-v3,indic --sets cv_hi:60,fleurs_pa_in:60,fleurs_hi_in:60 \
                          --codec amr_nb --device cuda --out bakeoff.csv

models : fw:<size>   faster-whisper (tiny/base/small/medium/large-v3/distil-...)
         indic       AI4Bharat IndicConformer 600M multilingual (CTC), needs transformers + trust_remote_code
sets   : cv_hi:<n>        local Common Voice Hindi (data-curation/...cv-corpus...), first n test clips
         fleurs_<lang>:<n> Google FLEURS test split via Hugging Face (pa_in, hi_in, en_us); downloaded to ./fleurs_cache
Metrics: WER/CER on text normalised to lossy Roman (pharos.text.normalize), so Devanagari/Gurmukhi/Roman spellings compare."""
import argparse, csv, glob, os, subprocess, sys, tarfile, tempfile, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pharos.text import normalize
sys.path.insert(0, os.path.dirname(__file__))
import telephony_channel as tc

LANG = {"cv_hi": "hi", "fleurs_pa_in": "pa", "fleurs_hi_in": "hi", "fleurs_en_us": "en"}


def edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]


def load_wav(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def sets_cv_hi(n):
    root = glob.glob(os.path.join(os.path.dirname(__file__), "..", "data-curation", "*cv-corpus*", "cv-corpus-*", "hi"))[0]
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(root, "test.tsv"), encoding="utf-8")][1:n + 1]
    return [(os.path.join(root, "clips", r[1]), r[3]) for r in rows]  # tsv: client_id, path, sentence_id, sentence, ...


def sets_fleurs(code, n):
    from huggingface_hub import hf_hub_download
    lang = code.replace("fleurs_", "")
    tsv = hf_hub_download("google/fleurs", f"data/{lang}/test.tsv", repo_type="dataset", local_dir="fleurs_cache")
    tgz = hf_hub_download("google/fleurs", f"data/{lang}/audio/test.tar.gz", repo_type="dataset", local_dir="fleurs_cache")
    out = os.path.join("fleurs_cache", lang, "test_audio")
    if not os.path.isdir(out):
        with tarfile.open(tgz) as t: t.extractall(os.path.dirname(out))
    rows = [l.rstrip("\n").split("\t") for l in open(tsv, encoding="utf-8")]
    seen, res = set(), []
    for r in rows:  # tsv: id, file_name, raw_transcription, transcription, ...
        if r[1] in seen: continue
        seen.add(r[1]); p = glob.glob(os.path.join("fleurs_cache", lang, "**", r[1]), recursive=True)
        if p: res.append((p[0], r[2]))
        if len(res) >= n: break
    return res


def make_model(spec, device):
    kind, _, arg = spec.partition(":")
    if kind == "fw":
        from faster_whisper import WhisperModel
        m = WhisperModel(arg, device=device, compute_type="float16" if device == "cuda" else "int8")
        return lambda pcm, lang: " ".join(s.text for s in m.transcribe(pcm, language=lang, beam_size=1, vad_filter=False,
                                                                       condition_on_previous_text=False, temperature=0.0)[0])
    if kind == "indic":  # gated repo: huggingface_hub.login() once; pharos.asr.IndicASR downloads + patches the loader
        from pharos.asr import IndicASR
        m = IndicASR(device)
        return lambda pcm, lang: m(pcm, lang)
    raise SystemExit("unknown model " + spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="fw:small"); ap.add_argument("--sets", default="cv_hi:30")
    ap.add_argument("--codec", default="amr_nb", help="none | amr_nb | amr_wb | g711 | opus")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--out", default="bakeoff.csv")
    ap.add_argument("--chunk", type=float, default=5.0)
    a = ap.parse_args()
    data = {}
    for s in a.sets.split(","):
        name, n = s.split(":"); n = int(n)
        data[name] = sets_cv_hi(n) if name == "cv_hi" else sets_fleurs(name, n)
    rows = []
    for spec in a.models.split(","):
        asr = make_model(spec, a.device)
        for name, items in data.items():
            ew = nw = ec = nc = 0; lat = []; secs = 0.0
            for path, ref in items:
                src = path
                if a.codec != "none":
                    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
                    wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
                    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "1", "-ar", "16000", wav], check=True)
                    tc.simulate(wav, tmp, a.codec); src = tmp
                pcm = load_wav(src)[: int(30 * 16000)]
                t0 = time.perf_counter(); hyp = asr(pcm, LANG[name]); dt = time.perf_counter() - t0
                lat.append(dt / max(len(pcm) / 16000 / a.chunk, 1.0)); secs += len(pcm) / 16000   # seconds per 5 s of audio
                r, h = normalize(ref).split(), normalize(hyp).split()
                ew += edit(r, h); nw += len(r)
                rc, hc = list(normalize(ref).replace(" ", "")), list(normalize(hyp).replace(" ", ""))
                ec += edit(rc, hc); nc += len(rc)
            rows.append([spec, name, a.codec, a.device, len(items), round(100 * ew / nw, 1), round(100 * ec / nc, 1),
                         round(float(np.median(lat)), 2), round(float(np.percentile(lat, 90)), 2)])
            print(rows[-1], flush=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["model", "set", "codec", "device", "n", "WER%", "CER%", "sec_per_5s_median", "sec_per_5s_p90"]); w.writerows(rows)


if __name__ == "__main__":
    main()
