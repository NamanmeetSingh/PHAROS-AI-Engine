"""Entity tagger evaluation (grouped 5-fold by scam-story family, entity-level exact span + type match) and, with --save, the shipping model.
    python train/train_ner.py [--save models/ner.joblib]
Variants: gazetteer only (seed + the training entities, fuzzy) | CRF without gazetteer features (pure context learning) | CRF with gazetteer features (shipped).
`recall on unseen strings` counts only test entities whose normalised text is NOT among the training annotations: it shows what the CRF learns beyond a lookup list.
The gold labels mark the telling entities, not every bank name, so precision is a lower bound."""
import argparse, json, os, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import data as DT
from pharos.entities import EntityTagger, TYPES, prf
from pharos.text import normalize


def items(ds):
    """(text, [gold entities], family) per remote/local turn that has text; ASR-style copies carry no gold spans and are left out"""
    return [(t["text"], t.get("entities", []), d["family"]) for d in ds if "asr_stream" not in d for t in d["turns"]]


def spans_of(text, ents):
    low = text.lower(); out = []
    for e in ents:
        s = low.find(e["text"].lower())
        if s >= 0: out.append((s, s + len(e["text"]), e["type"]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--save"); ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    D = [d for d in DT.load(extra=()) if "asr_stream" not in d]
    variants = {"gazetteer only": dict(use_crf=False), "CRF, no gazetteer features": dict(use_gaz_feats=False), "CRF + fuzzy gazetteer (shipped)": dict()}
    agg = {v: dict(all=[], by=collections.defaultdict(list), unseen=[0, 0]) for v in variants}
    for fi, (tr, te) in enumerate(DT.folds(D, a.folds)):
        train, test = items([D[i] for i in tr]), items([D[i] for i in te])
        seen = {normalize(e["text"]) for _, es, _ in train for e in es}
        for v, kw in variants.items():
            tg = EntityTagger.fit([t for t, _, _ in train], [e for _, e, _ in train], groups=[g for _, _, g in train], **kw)
            for text, ents, _ in test:
                gold = spans_of(text, ents); pred = [(e["start"], e["end"], e["type"]) for e in tg.tag(text)]
                agg[v]["all"].append((gold, pred))
                for typ in TYPES: agg[v]["by"][typ].append(([g for g in gold if g[2] == typ], [p for p in pred if p[2] == typ]))
                for g in gold:
                    if normalize(text[g[0]:g[1]]) not in seen: agg[v]["unseen"][1] += 1; agg[v]["unseen"][0] += g in pred
        print(f"fold {fi} done", flush=True)
    print(f"\n{'variant':34s} {'P':>6s} {'R':>6s} {'F1':>6s}   " + "  ".join(f"{t:>10s}" for t in TYPES) + "   recall on unseen strings")
    for v in variants:
        r = prf(*zip(*agg[v]["all"])); line = f"{v:34s} {r['P']:6.3f} {r['R']:6.3f} {r['F1']:6.3f}   "
        line += "  ".join(f"{prf(*zip(*agg[v]['by'][t]))['F1']:10.3f}" for t in TYPES)
        u = agg[v]["unseen"]; print(line + f"   {u[0]}/{u[1]} ({100 * u[0] / max(1, u[1]):.0f}%)")
    n = sum(1 for _, es, _ in items(D) for _ in es)
    print(f"({n} gold entities in {sum(1 for d in D for _ in d['turns'])} turns; F1 per type in columns)")
    if a.save:
        import joblib
        all_ = items(D); tg = EntityTagger.fit([t for t, _, _ in all_], [e for _, e, _ in all_], groups=[g for _, _, g in all_])
        joblib.dump(tg, a.save); print("saved", a.save)


if __name__ == "__main__":
    main()
