"""Authoring helpers for data-v2 dialogue batches (see README.md for the schema).
A batch file defines DATA = [D(...), ...]; build.py collects every batch_*.py into dialogues.jsonl."""

AUT, FIN, ISO, URG, CRD, REM, THR = ("authority_impersonation", "financial_coercion", "isolation_tactic",
                                      "urgency_pressure", "credential_request", "remote_access_request", "threat")


def R(text, risk=0, intents=(), ents=()):
    """remote turn (the other party). ents = [(substring, TYPE)]"""
    return {"spk": "remote", "text": text, "risk": risk, "intents": list(intents),
            "entities": [{"text": t, "type": k} for t, k in ents]}


def L(text, risk=0):
    """local turn (the phone's owner)"""
    return {"spk": "local", "text": text, "risk": risk, "intents": [], "entities": []}


def D(id, label, scen, fam, lang, script, turns, comp=None, hard=False, note=None):
    """comp = index of the local turn where the victim complies (scam only).
    note starting with 'mirrors' = written after reading a real recording; excluded from training when
    that recording is used as the frozen real-world test (see train/train_intent.py)."""
    first = next((i for i, t in enumerate(turns) if t["risk"] >= 2), None) if label == "scam" else None
    d = {"id": id, "label": label, "scenario": scen, "family": f"{scen}/{fam}", "language": lang,
         "script": script, "hard_negative": hard,
         "turns": [{"t": i, **t} for i, t in enumerate(turns)],
         "first_risk_turn": first, "compromise_turn": comp}
    if note: d["note"] = note
    return d
