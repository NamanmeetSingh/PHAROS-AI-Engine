"""Collect every batch_*.py (each exposes DATA) into dialogues.jsonl, then validate.
    python build.py"""
import glob, importlib, json, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
rows = []
for p in sorted(glob.glob(os.path.join(here, "batch_*.py"))):
    rows += importlib.import_module(os.path.basename(p)[:-3]).DATA
if "--review" in sys.argv:  # sheet for native speakers (Excel-friendly): one row per turn of every non-English dialogue
    import csv
    with open(os.path.join(here, "review_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "language", "turn", "speaker", "text", "natural? (Y/N)", "corrected text (if N)"])
        for d in rows:
            if d["language"] != "en":
                for t in d["turns"]: w.writerow([d["id"], d["language"], t["t"], t["spk"], t["text"], "", ""])
    print("wrote review_sheet.csv")
out = os.path.join(here, "dialogues.jsonl")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for d in rows: f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(len(rows), "dialogues ->", out)
sys.exit(subprocess.call([sys.executable, os.path.join(here, "..", "tools", "validate_dialogues.py"), out]))
