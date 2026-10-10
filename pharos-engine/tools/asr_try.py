"""Transcribe one recording with several ASR models, 5 s chunks, and print text + time per chunk.
    python asr_try.py call.mpeg --models fw:small,fw:large-v3,indic --lang hi [--device cuda] [--seconds 60]
Use it on the hard cases (e.g. Recordings/r10, Hindi/Punjabi narrowband) to see which model survives the phone channel."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from asr_bakeoff import load_wav, make_model

ap = argparse.ArgumentParser()
ap.add_argument("file"); ap.add_argument("--models", default="fw:small"); ap.add_argument("--lang", default=None)
ap.add_argument("--device", default="cpu"); ap.add_argument("--chunk", type=float, default=5.0); ap.add_argument("--seconds", type=float, default=60)
a = ap.parse_args()
pcm = load_wav(a.file)[: int(a.seconds * 16000)]
n = int(a.chunk * 16000)
for spec in a.models.split(","):
    asr = make_model(spec, a.device)
    print(f"\n=== {spec} (language={a.lang}) ===")
    ts = []
    for i in range(0, len(pcm) - n // 2, n):
        t0 = time.perf_counter(); txt = asr(pcm[i:i + n], a.lang); dt = time.perf_counter() - t0
        ts.append(dt); print(f"[{i / 16000:5.1f}s {dt:4.1f}s] {txt.strip()}")
    print(f"median {sorted(ts)[len(ts) // 2]:.2f} s per {a.chunk:.0f} s chunk")
