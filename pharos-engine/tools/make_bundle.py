"""Zips pharos-engine (code only, no data/audio/cache) for upload to Colab:
    python make_bundle.py [--with-model]   -> ../pharos-engine.zip   (--with-model adds the two intent models, ~30 MB)"""
import os, sys, zipfile

root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
out = os.path.join(os.path.dirname(root), "pharos-engine.zip")
skip_dirs = {"__pycache__", "cache", "data-curation", ".ipynb_checkpoints", "track-a-model-training", "models"}
skip_ext = {".ipynb", ".mp3", ".mpeg", ".wav", ".md"}
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in skip_dirs]
        for f in files:
            if os.path.splitext(f)[1] in skip_ext and not (f.endswith(".md") and "data-v2" in d): continue
            z.write(os.path.join(d, f), os.path.join("pharos-engine", os.path.relpath(os.path.join(d, f), root))); n += 1
    if "--with-model" in sys.argv:
        for m in ("intent.joblib", "intent_nomirrors_asr.joblib", "ner.joblib"):   # shipping model + the evaluation model (trained without the 3 near-copies of real calls) + the entity tagger
            if os.path.exists(os.path.join(root, "models", m)): z.write(os.path.join(root, "models", m), "pharos-engine/models/" + m); n += 1
print(n, "files ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")

if "--recordings" in sys.argv:  # the labelled real calls for the GPU replay (Recordings.zip: labels.csv, events.csv + the audio files they list)
    import csv
    rec = os.path.join(os.path.dirname(root), "Recordings")
    with zipfile.ZipFile(os.path.join(os.path.dirname(root), "Recordings.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("labels.csv", "events.csv"): z.write(os.path.join(rec, f), "Recordings/" + f)
        for r in csv.DictReader(open(os.path.join(rec, "labels.csv"), encoding="utf-8-sig")): z.write(os.path.join(rec, r["file"]), "Recordings/" + r["file"])
    print("Recordings.zip written")
