"""Run clean audio through a real phone codec so training data matches what the PHAROS app captures.

Why: the Android app records the Airtel downlink as narrowband (measured: 0.000% of energy above 4 kHz).
Models trained on clean 16 kHz audio never see that. The final resample uses soxr precision 28 because
ffmpeg's default resampler leaves imaging at 4-6 kHz (-93 dB) that the real channel does not have (-125 dB).

    python telephony_channel.py in.wav out.wav --codec amr_nb [--snr 25]
    python telephony_channel.py --selftest
Needs ffmpeg with libopencore_amrnb, libvo_amrwbenc, libgsm, libopus (the chocolatey build has them).
"""
import argparse, os, random, subprocess, sys, tempfile, wave
import numpy as np

# codec -> (encode args, file ext, bitrates in kbit/s). Rates are the standard AMR modes / typical VoIP rates.
CODECS = {
    "amr_nb": (["-ar", "8000", "-c:a", "libopencore_amrnb"], ".amr", [4.75, 5.9, 7.4, 10.2, 12.2]),
    "amr_wb": (["-ar", "16000", "-c:a", "libvo_amrwbenc", "-f", "amr"], ".awb", [8.85, 12.65, 15.85, 19.85, 23.85]),
    "g711": (["-ar", "8000", "-c:a", "pcm_mulaw"], ".wav", [64]),
    "gsm": (["-ar", "8000", "-c:a", "libgsm"], ".gsm", [13]),
    "opus": (["-ar", "16000", "-c:a", "libopus", "-application", "voip"], ".opus", [12, 16, 24]),
}
# ponytail: guessed mix of what an Indian cellular/VoIP call uses; retune once you know the real split.
WEIGHTS = {"amr_nb": 0.40, "amr_wb": 0.35, "opus": 0.15, "g711": 0.05, "gsm": 0.05}


def _ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)


def simulate(src, dst, codec="amr_nb", bitrate=None, snr_db=None, rng=random):
    enc, ext, rates = CODECS[codec]
    kbps = bitrate or rng.choice(rates)
    br = [] if codec == "g711" else ["-b:a", f"{kbps}k"]
    with tempfile.TemporaryDirectory() as t:
        coded = os.path.join(t, "c" + ext)
        _ff("-i", src, "-ac", "1", *enc, *br, coded)
        _ff("-i", coded, "-af", "aresample=resampler=soxr:precision=28", "-ar", "16000", "-sample_fmt", "s16", dst)
    if snr_db is not None:  # additive noise AFTER the codec = line/handset noise, not codec-shaped
        with wave.open(dst) as w:
            p, x = w.getparams(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(size=x.size)
        noise *= np.sqrt(np.mean(x**2) / 10 ** (snr_db / 10)) / (noise.std() + 1e-12)
        with wave.open(dst, "wb") as w:
            w.setparams(p)
            w.writeframes(np.clip(x + noise, -32768, 32767).astype(np.int16).tobytes())
    return codec, kbps


def random_channel(src, dst, rng=random):
    codec = rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
    snr = rng.choice([None, 35, 25, 18])
    return (*simulate(src, dst, codec, snr_db=snr, rng=rng), snr)


def _band_db(path, lo, hi):
    from scipy.signal import welch
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768.0
    f, p = welch(x, fs=16000, nperseg=1024)
    return 10 * np.log10(p[(f >= lo) & (f < hi)].mean() + 1e-20)


def selftest():
    """White noise through each codec: narrowband codecs must have NO 4-6 kHz energy, wideband ones must keep it."""
    with tempfile.TemporaryDirectory() as t:
        src = os.path.join(t, "n.wav")
        x = (np.random.default_rng(0).normal(size=16000 * 3) * 3000).astype(np.int16)
        with wave.open(src, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())
        for codec, narrow in [("amr_nb", True), ("g711", True), ("gsm", True), ("amr_wb", False), ("opus", False)]:
            out = os.path.join(t, codec + ".wav"); simulate(src, out, codec, rng=random.Random(0))
            gap = _band_db(out, 500, 3000) - _band_db(out, 4200, 6000)
            ok = gap > 55 if narrow else gap < 30
            print(f"{codec:7s} speech-band minus 4.2-6k = {gap:6.1f} dB  {'narrowband' if narrow else 'wideband'}  {'ok' if ok else 'FAIL'}")
            assert ok, codec
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?"); ap.add_argument("dst", nargs="?")
    ap.add_argument("--codec", default="amr_nb", choices=CODECS); ap.add_argument("--snr", type=float)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest()
    elif a.src and a.dst: print(simulate(a.src, a.dst, a.codec, snr_db=a.snr))
    else: ap.error("give src dst, or --selftest")
