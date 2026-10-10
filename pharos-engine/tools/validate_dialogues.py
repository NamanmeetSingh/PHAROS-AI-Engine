"""Validate a dialogue .jsonl against pharos-engine/data-v2/README.md and print dataset stats.
    python validate_dialogues.py file.jsonl [more.jsonl ...]   (exit 1 on any error)"""
import collections, json, re, sys

LABELS = {"scam", "benign"}
LANGS = {"en", "hi", "pa", "hinglish", "punglish"}
SCRIPTS = {"roman", "devanagari", "gurmukhi", "mixed"}
INTENTS = {"authority_impersonation", "financial_coercion", "isolation_tactic", "urgency_pressure",
           "credential_request", "remote_access_request", "threat"}
ENT = {"ORG", "TOOL", "DOC", "CRED", "AMOUNT"}
BLOCK = {"devanagari": r"[ऀ-ॿ]", "gurmukhi": r"[਀-੿]", "roman": r"[A-Za-z]"}


def check(d, seen):
    e = []
    for k in ("id", "label", "scenario", "family", "language", "script", "turns", "first_risk_turn", "compromise_turn"):
        if k not in d: e.append(f"missing {k}")
    if e: return e
    if d["id"] in seen: e.append("duplicate id")
    if d["label"] not in LABELS: e.append("bad label")
    if d["language"] not in LANGS: e.append("bad language")
    if d["script"] not in SCRIPTS: e.append("bad script")
    if not d["family"].startswith(d["scenario"] + "/"): e.append("family must start with 'scenario/'")
    T = d["turns"]
    if len(T) < 4: e.append("fewer than 4 turns")
    for i, t in enumerate(T):
        if t.get("t") != i: e.append(f"turn {i}: t != index")
        if t.get("spk") not in ("remote", "local"): e.append(f"turn {i}: bad spk")
        if not str(t.get("text", "")).strip(): e.append(f"turn {i}: empty text")
        if t.get("risk") not in (0, 1, 2, 3): e.append(f"turn {i}: bad risk")
        if not set(t.get("intents", [])) <= INTENTS: e.append(f"turn {i}: bad intents")
        for x in t.get("entities", []):
            if x.get("type") not in ENT: e.append(f"turn {i}: bad entity type")
            elif x.get("text") not in t["text"]: e.append(f"turn {i}: entity '{x.get('text')}' not in text")
        if t.get("spk") == "local" and t.get("risk", 0) > 1: e.append(f"turn {i}: local turn with risk>1")
    first = next((i for i, t in enumerate(T) if t.get("risk", 0) >= 2), None)
    if d["first_risk_turn"] != first: e.append(f"first_risk_turn {d['first_risk_turn']} != computed {first}")
    if d["label"] == "benign" and (d["first_risk_turn"] is not None or d["compromise_turn"] is not None):
        e.append("benign must have null first_risk_turn/compromise_turn")
    ct = d["compromise_turn"]
    if ct is not None and not (isinstance(ct, int) and 0 <= ct < len(T) and T[ct]["spk"] == "local"):
        e.append("compromise_turn must be a local turn index")
    if d["script"] in BLOCK and not all(re.search(BLOCK[d["script"]], t["text"]) for t in T):
        e.append(f"script says {d['script']} but a turn has none of those characters")
    return e


def main(paths):
    bad = 0; seen = set(); stats = collections.Counter(); texts = collections.Counter()
    for p in paths:
        for n, line in enumerate(open(p, encoding="utf-8-sig"), 1):
            if not line.strip(): continue
            try: d = json.loads(line)
            except json.JSONDecodeError as ex: print(f"{p}:{n}: invalid JSON: {ex}"); bad += 1; continue
            errs = check(d, seen)
            seen.add(d.get("id"))
            for t in d.get("turns", []): texts[t.get("text")] += 1
            for m in errs: print(f"{p}:{n} [{d.get('id')}] {m}")
            bad += bool(errs)
            stats[(d.get("label"), d.get("language"))] += 1
    print(f"\n{len(seen)} dialogues, {bad} with errors, {sum(c > 1 for c in texts.values())} repeated turn texts")
    for k, v in sorted(stats.items(), key=str): print(f"  {k[0]:7s} {k[1]:9s} {v}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) if len(sys.argv) > 1 else print(__doc__) or 2)
