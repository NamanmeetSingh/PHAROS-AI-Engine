"""Offline replayer: feeds a recording through the Engine exactly as the app would (fixed-length chunks, in order)
and reports time-to-alert. This is how the engine is evaluated without a phone.
    python -m pharos.replay Recordings/xxx.mpeg [--chunk 5] [--overlap 0] [--model models/intent.joblib]
    python -m pharos.replay --eval [--chunk 5] [--model ...]     all Recordings/ listed in labels.csv, with events.csv"""
import argparse, csv, os, subprocess, sys, time
import numpy as np
from .asr import Cached, Hybrid, IndicASR, Transcriber
from .engine import Chunk, Engine

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "Recordings")


def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def replay(eng, pcm, cid, chunk_s=5.0, overlap_s=0.0, verbose=True):
    """-> list of (audio_end_s, wall_ready_s, Verdict). wall_ready = audio end + processing time (the real-time latency)."""
    eng.start_call(cid)
    n, step = int(chunk_s * 16000), int((chunk_s - overlap_s) * 16000)
    out, backlog, i = [], 0.0, 0
    for s in range(0, max(1, len(pcm) - int(overlap_s * 16000)), step):
        seg = pcm[s:s + n]
        if len(seg) < 8000: break
        v = eng.on_chunk(Chunk(cid, i, "mixed", int(s / 16), seg), overlap_ms=int(overlap_s * 1000))
        end = (s + len(seg)) / 16000
        proc = (v.asr_ms + v.nlp_ms) / 1000
        ready = max(end, backlog) + proc          # a chunk can't be processed before the previous one finished
        backlog = ready
        out.append((end, ready, v))
        if verbose: print(f"  {end:6.1f}s  {v.level:5s} {v.score:.2f}  asr {v.asr_ms:5.0f}ms  | {v.text[:90]}")
        i += 1
    eng.end_call(cid)
    return out


def first(tl, level):
    """(audio time the level was decided, wall-clock time the user would see it) or None"""
    return next(((e, r) for e, r, v in tl if v.level == level or (level == "warn" and v.level == "scam")), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?"); ap.add_argument("--eval", action="store_true")
    ap.add_argument("--chunk", type=float, default=5.0); ap.add_argument("--overlap", type=float, default=0.0)
    ap.add_argument("--model"); ap.add_argument("--asr", default="small")
    ap.add_argument("--voice", help="voice_v2.pth: adds the synthetic-voice detector")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--indic", action="store_true", help="add IndicConformer for Hindi/Punjabi calls")
    ap.add_argument("--cache", help="ASR cache json (reuse transcripts across NLP experiments)")
    ap.add_argument("--only", help="comma-separated recording ids for --eval")
    ap.add_argument("--verbose", action="store_true", help="print every chunk in --eval")
    a = ap.parse_args()
    asr = Transcriber(a.asr, device=a.device, compute="float16" if a.device == "cuda" else "int8")
    if a.indic: asr = Hybrid(asr, IndicASR(a.device))
    if a.cache: asr = Cached(asr, a.cache)
    voice = None
    if a.voice:
        from .acoustic import load_detector
        voice = load_detector(a.voice, a.device)
    eng = Engine(asr, a.model, voice)
    if a.file:
        replay(eng, load(a.file), "call", a.chunk, a.overlap)
        if a.cache: asr.save()
        return
    ev = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "events.csv"), encoding="utf-8-sig"))}
    print("times in seconds. warn@/scam@ = audio time when the engine decided; +wall = when the user sees it (adds ASR time and queueing)")
    print(f"{'id':4s} {'truth':8s} {'first_risk':>10s} {'warn@':>6s} {'scam@':>6s} {'scam+wall':>9s} {'compromise':>10s} {'ms/chunk(med)':>13s}  verdict")
    for r in csv.DictReader(open(os.path.join(ROOT, "labels.csv"), encoding="utf-8-sig")):
        i, truth = r["id"], r["label (scam | non_scam)"]
        if a.only and i not in a.only.split(","): continue
        tl = replay(eng, load(os.path.join(ROOT, r["file"])), i, a.chunk, a.overlap, verbose=a.verbose)
        if a.cache: asr.save()
        w, s = first(tl, "warn"), first(tl, "scam")
        e = ev.get(i, {})
        lat = np.median([(v.asr_ms + v.nlp_ms) for _, _, v in tl])
        fr, cp = e.get("first_risk_s") or "", e.get("compromise_s") or ""
        ok = ("scam" if s else "warn" if w else "safe")
        f = lambda x, k: ("%.0f" % x[k]) if x else "-"
        print(f"{i:4s} {truth:8s} {fr:>10s} {f(w, 0):>6s} {f(s, 0):>6s} {f(s, 1):>9s} {cp:>10s} {lat:13.0f}  {ok}")


if __name__ == "__main__":
    main()
