"""Figures for the report, from cached GPU transcripts (no GPU needed):
    python make_figures.py          -> figures/real_calls.png (per recording: fusion score over time, thresholds, first risky ask, compromise, alert moments)"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
from pharos.asr import Cached, Transcriber
from pharos.engine import Chunk, Engine
from pharos.replay import ROOT, load

MODEL = os.path.join(here, "..", "models", "intent_nomirrors_asr.joblib")
CACHE = os.path.join(here, "..", "cache", "asr_gpu_nomirrors.json")
OUT = os.path.join(here, "..", "figures"); os.makedirs(OUT, exist_ok=True)


def main():
    eng = Engine(Cached(Transcriber("small", device="cpu", compute="int8"), CACHE), MODEL)
    ev = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "events.csv"), encoding="utf-8-sig"))}
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels.csv"), encoding="utf-8-sig")))
    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharey=True)
    col = {"safe": "#2e7d32", "warn": "#f9a825", "scam": "#c62828"}
    for ax, r in zip(axes.flat, rows):
        i, truth = r["id"], r["label (scam | non_scam)"]
        pcm = load(os.path.join(ROOT, r["file"])); eng.start_call(i); t, sc, lv = [], [], []
        for k, s in enumerate(range(0, len(pcm) - 8000, 80000)):
            v = eng.on_chunk(Chunk(i, k, "mixed", s // 16, pcm[s:s + 80000]))
            t.append((s + min(80000, len(pcm) - s)) / 16000); sc.append(v.score); lv.append(v.level)
        eng.end_call(i)
        ax.axhline(0.5, color="#f9a825", lw=0.8, ls=":"); ax.axhline(0.9, color="#c62828", lw=0.8, ls=":")
        ax.plot(t, sc, color="#37474f", lw=1.2)
        ax.scatter(t, sc, c=[col[x] for x in lv], s=22, zorder=3)
        e = ev.get(i, {})
        if e.get("first_risk_s"): ax.axvline(float(e["first_risk_s"]), color="#1565c0", ls="--", lw=1.2, label="first risky ask")
        if e.get("compromise_s"): ax.axvline(float(e["compromise_s"]), color="black", ls="-", lw=2, label="victim complies")
        ax.set_title(f"{i}  ({'scam' if truth == 'scam' else 'not a scam'})", fontsize=11); ax.set_ylim(0, 1.02); ax.set_xlabel("seconds of audio")
        if ax in axes[:, 0]: ax.set_ylabel("rolling risk score")
        if i == "r18": ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("PHAROS on the team's 10 real recordings (GPU transcripts, independent model): dots = chunk verdict (green safe, amber warn, red scam)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "real_calls.png"), dpi=130); print("wrote", os.path.join(OUT, "real_calls.png"))


if __name__ == "__main__":
    main()
