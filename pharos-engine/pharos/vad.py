"""Phase 1 pruning step: a chunk with no speech never reaches ASR, the voice detector, the urgency tracker or the fusion.

Silero VAD, whose ONNX model ships inside faster-whisper (no extra download); about 18 ms per 5 s chunk on a laptop CPU.
On the 10 real recordings it prunes 4 of 159 chunks (all trailing silence): 3 already transcribed to nothing and 1 to a hallucinated "A".
Real calls prune more (ring-back tone, the modem-gated uplink between the user's sentences)."""
import numpy as np

MIN_SPEECH_S = 0.4


def segments(pcm):
    """[(start, end)] of the speech in the chunk, in samples."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    sp = get_speech_timestamps(np.asarray(pcm, np.float32), VadOptions(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=300))
    return [(x["start"], x["end"]) for x in sp]


def speech_seconds(pcm, sr=16000):
    return sum(b - a for a, b in segments(pcm)) / sr


def selftest():
    rng = np.random.default_rng(0)
    assert speech_seconds((rng.normal(0, 0.003, 80000)).astype(np.float32)) < MIN_SPEECH_S      # a quiet noise floor is pruned
    assert speech_seconds(np.zeros(80000, np.float32)) == 0.0
    import os
    from .replay import ROOT, load
    f = os.path.join(ROOT, "audio_recording.mpeg")
    if os.path.exists(f): assert speech_seconds(load(f)[:80000]) > 1.0                              # real speech is kept
    print("vad selftest ok")


if __name__ == "__main__":
    selftest()
