"""End-to-end check of the engine with every optional part switched on, offline (scripted ASR, no audio, no GPU, a hashed-n-gram stand-in for the sentence encoder):
TF-IDF model + dense member in a stacked ensemble, entity evidence, the online learner, the knowledge base, persistence of the online state across a restart.
    python train/smoke_engine_full.py"""
import json, os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import data as DT
from pharos.dense import DenseIntent, HashEncoder
from pharos.engine import Chunk, Engine
from pharos.ensemble import IntentEnsemble, Member, Stacker
from pharos.intent import IntentModel
from pharos.online import ReplayMemory
from pharos.fusion import FusionParams


def main():
    D = DT.load(extra=())[:160]
    R = DT.train_rows(D)
    tf = IntentModel().fit([r["x"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
    dn = DenseIntent(HashEncoder(96)).fit([r["xr"] for r in R], [r["risk"] for r in R], [r["ints"] for r in R], [r["fam"] for r in R])
    ens = IntentEnsemble([Member("tfidf", tf, "tfidf"), Member("dense", dn, "raw")], Stacker(2))
    d = tempfile.mkdtemp(); ens.save(d, fusion=FusionParams(ema=0.6, peak_w=3, t_warn=0.5, t_scam=0.9, need_intents=2, comp_thr=0.7).__dict__, replay=ReplayMemory.from_rows(R, keep=1200).to_dict())
    ner_path = os.path.join(HERE, "..", "models", "ner.joblib")
    ner = None
    if os.path.exists(ner_path):
        import joblib; ner = joblib.load(ner_path)
    scam = next(x for x in D if x["label"] == "scam" and x["language"] == "en")
    benign = next(x for x in D if x["label"] == "benign" and x["language"] == "en" and x.get("hard_negative"))
    online_dir = os.path.join(d, "online")

    def run(eng, dlg, call):
        turns = iter([t["text"] for t in dlg["turns"] if t["spk"] == "remote"])
        eng.asr = lambda pcm, state: ({"w": next(turns, "")}, "en", 1.0)
        eng.start_call(call); out = []
        for i in range(sum(1 for t in dlg["turns"] if t["spk"] == "remote")):
            out.append(eng.on_chunk(Chunk(call, i, "remote", i * 5000, np.zeros(80000, np.float32))))
        eng.end_call(call); return out

    eng = Engine(None, ensemble_dir=d, online_dir=online_dir, ner=ner, vad=False, kb_path=os.path.join(d, "kb.json"))
    print("loaded:", eng.status())
    assert eng.status()["intent_members"] == ["tfidf", "dense"] and eng.online is not None
    v = run(eng, scam, "s1")
    print("scam dialogue levels:", [x.level for x in v], "| last evidence:", v[-1].evidence[:3], "| committee spread %.2f" % v[-1].unc)
    n_kb = len(eng.model.kbtext)
    added = eng.learn("s1", "scam"); rep = eng.last_online
    print("learn(scam): kb windows added", added, "| online:", {k: v_ for k, v_ in rep.items() if k in ("ok", "windows", "replay", "version")}, "| accepted heads", sum(1 for h in rep["heads"].values() if h["ok"]), "of", len(rep["heads"]))
    assert added > 0 and len(eng.model.kbtext) > n_kb and rep["ok"]
    vb = run(eng, benign, "b1")
    added = eng.learn("b1", "safe"); print("learn(safe):", added, "| versions:", eng.online.version, "| drift max %.4f" % max(eng.online.status()["drift"].values()))
    # restart: the online state (weights, version) and the knowledge base come back from disk
    ver = eng.online.version
    eng2 = Engine(None, ensemble_dir=d, online_dir=online_dir, ner=ner, vad=False, kb_path=os.path.join(d, "kb.json"))
    assert eng2.online.version == ver, (eng2.online.version, ver)
    assert eng2.status()["learned_windows"] == eng.status()["learned_windows"]
    a = eng.ens.predict(["x"], ["please tell me the otp right now"])[0]; b = eng2.ens.predict(["x"], ["please tell me the otp right now"])[0]
    assert np.allclose(a, b, atol=1e-6), (a, b)
    eng2.online.rollback(0); assert eng2.online.version == 0
    print("full engine smoke test ok (ner %s)" % ("on" if ner is not None else "not found"))


if __name__ == "__main__":
    main()
