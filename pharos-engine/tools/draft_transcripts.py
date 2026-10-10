"""Draft transcripts for Recordings/ with faster-whisper, and time the ASR per file.
    python draft_transcripts.py [--model small] [--lang en]    -> Recordings/transcripts/<id>.txt (+ asr_timing.csv)
The output is a DRAFT for a teammate to correct: ASR errors on narrowband Indian-accented speech are expected."""
import argparse, csv, os, subprocess, time
import numpy as np
from faster_whisper import WhisperModel


def load(path):  # ffmpeg -> 16 kHz mono float32; faster-whisper's own av decoder breaks with newer av releases
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "Recordings")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="small")
ap.add_argument("--lang", default=None, help="force language, default auto per file")
ap.add_argument("--redo", action="store_true", help="re-transcribe files that already have a draft")
a = ap.parse_args()

model = WhisperModel(a.model, device="cpu", compute_type="int8")
out = os.path.join(ROOT, "transcripts"); os.makedirs(out, exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(ROOT, "labels.csv"), encoding="utf-8-sig")))
timing = []
for r in rows:
    path = os.path.join(ROOT, r["file"])
    if os.path.exists(os.path.join(out, r["id"] + ".txt")) and not a.redo: continue
    t0 = time.time()
    # temperature=0 only: the default fallback ladder re-decodes a window up to 6x on hard (Hindi/Punjabi) audio
    segs, info = model.transcribe(load(path), language=a.lang, beam_size=1, vad_filter=True,
                                  condition_on_previous_text=False, temperature=0.0)
    segs = list(segs)
    dt = time.time() - t0
    with open(os.path.join(out, r["id"] + ".txt"), "w", encoding="utf-8") as f:
        f.write(f"# {r['id']} lang={info.language} p={info.language_probability:.2f} model={a.model}\n")
        for s in segs: f.write(f"[{s.start:6.1f}-{s.end:6.1f}] {s.text.strip()}\n")
    timing.append((r["id"], round(info.duration, 1), round(dt, 1), round(dt / info.duration, 2), info.language, round(info.language_probability, 2)))
    print(timing[-1], flush=True)
with open(os.path.join(out, "asr_timing.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "audio_s", "asr_s", "rtf", "lang", "p"]); w.writerows(timing)
