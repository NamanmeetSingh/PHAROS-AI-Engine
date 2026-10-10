"""HTTP front for the PHAROS engine. The Android app posts every chunk it records; the response is the verdict.

    cd pharos-engine && PHAROS_TOKEN=secret uvicorn server:app --host 0.0.0.0 --port 8765

    POST /v1/chunk?call=ID&index=N&channel=remote|local|mixed&start_ms=MS&overlap_ms=0   body: raw PCM16 LE mono 16 kHz
         -> {"level":"safe|warn|scam","score":0.62,"reason":"...","evidence":[...],"text":"...","asr_ms":..,"nlp_ms":..,"end_ms":..}
    POST /v1/end?call=ID
    POST /v1/feedback?call=ID&label=scam|safe     (user's verdict on a finished call)
    GET  /v1/health

Env: PHAROS_LOG_TEXT=1 prints what was heard into the log (off by default), PHAROS_TOKEN (required header X-Pharos-Token; no default on purpose: this service receives call audio),
     PHAROS_ASR (faster-whisper size, default small), PHAROS_DEVICE (cpu|cuda), PHAROS_MODEL (intent .joblib),
     PHAROS_INDIC=1 (+ PHAROS_INDIC_DIR) to add AI4Bharat IndicConformer for Hindi/Punjabi (GPU recommended),
     PHAROS_VOICE=path/to/voice_v2.pth to add the synthetic-voice detector, PHAROS_ADAPT=1 to learn thresholds from /v1/feedback.
Nothing is written to disk; chunks live in memory only while being processed. The phone app must ask the user's
consent before sending call audio off the device."""
import hmac, os, re, threading, time
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from pharos.asr import Hybrid, IndicASR, Transcriber
from pharos.engine import Chunk, Engine

TOKEN = os.environ.get("PHAROS_TOKEN")
if not TOKEN: raise SystemExit("set PHAROS_TOKEN (shared secret the app sends in X-Pharos-Token)")
FORCE = os.environ.get("PHAROS_FORCE_LEVEL")
dev = os.environ.get("PHAROS_DEVICE", "cpu")
asr = Transcriber(os.environ.get("PHAROS_ASR", "small"), device=dev, compute="float16" if dev == "cuda" else "int8")
if os.environ.get("PHAROS_INDIC") == "1": asr = Hybrid(asr, IndicASR(dev))   # Hindi/Punjabi calls also go through IndicConformer
voice = None
if os.environ.get("PHAROS_VOICE"):   # path to voice_v2.pth: adds the synthetic-voice signal (phase 2a)
    from pharos.acoustic import load_detector   # CNN (voice_v2.pth) or XLS-R (voice_ssl.pth), chosen by the checkpoint
    voice = load_detector(os.environ["PHAROS_VOICE"], dev)
    if os.environ.get("PHAROS_VOICE_THR") and hasattr(voice, "thr"): voice.thr = float(os.environ["PHAROS_VOICE_THR"])   # XLS-R only: score below this = synthetic
policy = None
if os.environ.get("PHAROS_ADAPT") == "1":    # per-deployment threshold personalisation from user feedback (pharos/feedback.py)
    from pharos.feedback import Policy
    policy = Policy(os.environ.get("PHAROS_FEEDBACK", os.path.join(os.path.dirname(__file__), "models", "feedback.json")))
engine = Engine(asr, os.environ.get("PHAROS_MODEL", os.path.join(os.path.dirname(__file__), "models", "intent.joblib")), voice, policy,
                kb_path=os.environ.get("PHAROS_KB") or (os.path.join(os.path.dirname(__file__), "models", "kb_live.json") if policy else None))
VERSION = "2.1"
MAX_BODY = 2_000_000          # bytes: about 60 s of 16 kHz PCM16; the app sends 3-10 s chunks
LOG_TEXT = os.environ.get("PHAROS_LOG_TEXT") == "1"   # off by default: what people said on a call must not end up in a log file
CALL_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
locks, last, early = {}, {}, {}
app = FastAPI(title="PHAROS engine", docs_url=None, redoc_url=None, openapi_url=None)   # no public API explorer


def ok_token(tok):
    return tok is not None and hmac.compare_digest(tok.encode(), TOKEN.encode())


def auth(tok):
    if not ok_token(tok): raise HTTPException(401, "bad token")


@app.get("/v1/health")
def health(x_pharos_token: str = Header(None)):
    """Open for liveness checks; what the server runs is only shown to a caller with the token (the app's "test connection")."""
    r = {"ok": True, "auth": ok_token(x_pharos_token)}
    if r["auth"]:
        r.update(version=VERSION, model_loaded=engine.model is not None, calls=len(engine.calls), asr=os.environ.get("PHAROS_ASR", "small"), device=dev,
                 indic=os.environ.get("PHAROS_INDIC") == "1", voice=voice is not None, adapt=policy is not None)
    return r


@app.post("/v1/chunk")
async def chunk(request: Request, call: str, index: int, channel: str = "mixed", start_ms: int = 0, overlap_ms: int = 0,
                x_pharos_token: str = Header(None)):
    auth(x_pharos_token)
    if channel not in ("remote", "local", "mixed"): raise HTTPException(400, "channel")
    if not CALL_ID.match(call) or not 0 <= index < 100000 or not 0 <= overlap_ms <= 5000: raise HTTPException(400, "bad parameter")
    if int(request.headers.get("content-length") or 0) > MAX_BODY: raise HTTPException(413, "chunk too large")
    body = await request.body()
    if len(body) > MAX_BODY: raise HTTPException(413, "chunk too large")
    pcm = np.frombuffer(body[: len(body) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    return await run_in_threadpool(_run, call, Chunk(call, index, channel, start_ms, pcm), overlap_ms)


def _run(call, ch, overlap_ms):  # blocking (ASR): runs in the threadpool so the event loop stays free
    now = time.time(); last[call] = now
    for c in [c for c, t in last.items() if now - t > 1800]:   # a call whose /v1/end never arrived (app killed, phone offline) is dropped after 30 min
        engine.end_call(c); locks.pop(c, None); last.pop(c, None)
    lock = locks.setdefault(call, threading.Lock())
    with lock:  # chunks of one call are processed in order
        if call not in engine.calls: engine.start_call(call)
        v = engine.on_chunk(ch, overlap_ms)
    print(f"[{call}#{ch.index} {ch.channel}] {v.level:5s} {v.score:.2f} asr={v.asr_ms:.0f}ms nlp={v.nlp_ms:.0f}ms" + (f" | {v.text[:90]}" if LOG_TEXT else ""), flush=True)
    if FORCE:  # debug only: lets the phone's alert path be tested without audio (PHAROS_FORCE_LEVEL=warn|scam)
        v.level, v.score, v.reason = FORCE, 0.95, "TEST: forced by PHAROS_FORCE_LEVEL"
    return {"level": v.level, "score": round(v.score, 3), "reason": v.reason, "evidence": v.evidence, "text": v.text,
            "asr_ms": round(v.asr_ms), "nlp_ms": round(v.nlp_ms), "end_ms": v.end_ms, "voice": round(v.voice, 2), "urgency": round(v.urgency, 2)}


@app.post("/v1/end")
def end(call: str, x_pharos_token: str = Header(None)):
    auth(x_pharos_token)
    engine.end_call(call); locks.pop(call, None); last.pop(call, None)
    if call in early and engine.policy:                                                  # the user answered while the call's last chunks were still queued
        lab = early.pop(call)
        if engine.policy.feedback(call, lab) is not None: engine.learn(call, lab)
    return {"ok": True}


@app.post("/v1/feedback")
def feedback(call: str, label: str, x_pharos_token: str = Header(None)):
    """The user's verdict on a finished call: label = scam | safe. Only used when PHAROS_ADAPT=1."""
    auth(x_pharos_token)
    if engine.policy and call in engine.calls:        # call still being analysed: credit it when /v1/end arrives
        early[call] = label
        return {"ok": True, "pending": True}
    r = engine.policy.feedback(call, label) if engine.policy else None
    learned = engine.learn(call, label) if r is not None else 0   # the retrieval knowledge base grows from the user's verdict too
    return {"ok": r is not None, "arm": r[0] if r else None, "reward": r[1] if r else None, "learned": learned}
