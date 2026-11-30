"""Give an existing model bundle (models/intent.joblib) the replay memory the online learner needs, WITHOUT changing the model: the weights, the vectorisers, the knowledge base
and the fusion parameters stay byte-for-byte what they were; only a 'replay' entry (training windows kept for rehearsal and for the validation gate) is added.
    python train/add_replay.py models/intent.joblib            (a backup is written next to it as <name>.pre_replay.joblib)
The windows are rebuilt from the dialogue corpus exactly as train_intent.py builds its training set (written + ASR-style dialogues, both views, clean + corrupted copies)."""
import os, shutil, sys
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import data as DT
from pharos.online import ReplayMemory


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "models", "intent.joblib")
    b = joblib.load(path)
    if b.get("replay"): print("already has a replay memory:", len(b["replay"]["texts"]), "windows"); return
    mirrors = "nomirrors" not in os.path.basename(path)            # the shipping model was trained with the mirror dialogues, the evaluation model without
    D = DT.load(no_mirrors=not mirrors)
    R = DT.train_rows(D)
    mem = ReplayMemory.from_rows(R, keep=4000, seed=0)
    shutil.copy(path, path.replace(".joblib", ".pre_replay.joblib"))
    b["replay"] = mem.to_dict()
    joblib.dump(b, path)
    print(f"{path}: replay memory of {len(mem)} windows ({int(mem.is_anchor.sum())} anchor, {int((~mem.is_anchor).sum())} replay) from {len(D)} dialogues; backup kept")


if __name__ == "__main__":
    main()
