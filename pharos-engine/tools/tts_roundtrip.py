"""TTS -> phone codec -> ASR round trip (Colab GPU). Turns the written dialogues into what the engine will really read:
each turn is spoken by a TTS voice (MMS-TTS), passed through a random phone-codec chain, and transcribed with the same ASR the
engine uses (Whisper, plus IndicConformer for Hindi/Punjabi). The output keeps every label and replaces the text with the ASR
output, so the intent model can be TRAINED and TESTED on ASR-style text (script mix, loanwords in Devanagari/Gurmukhi, errors)
instead of my clean text. Two caveats: one synthetic voice per language, and read-out speech is easier than a live call.

    import tts_roundtrip as rt; rt.run('../data-v2/dialogues.jsonl', 'asr_roundtrip.jsonl', device='cuda', indic=True)
Roman Hinglish/Punglish cannot be spoken by MMS-TTS (needs Devanagari/Gurmukhi/English input) and is skipped."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import voice_clone as vc
from pharos.asr import Hybrid, IndicASR, Transcriber

TTS = {"en": "eng", "hi": "hin", "pa": "pan"}


def run(src, out, device="cuda", indic=True, whisper="large-v3", limit=None, procs=None, skip=None):
    """skip = an earlier round-trip output: its dialogues (ids before '__asr_') are not spoken again."""
    dialogues = [json.loads(l) for l in open(src, encoding="utf-8-sig")]
    done_ids = {json.loads(l)["id"].split("__asr_")[0] for l in open(skip, encoding="utf-8-sig")} if skip else set()
    dialogues = [d for d in dialogues if d["language"] in TTS and d["id"] not in done_ids][:limit]
    w = Transcriber(whisper, device=device, compute="float16" if device == "cuda" else "int8")
    asr = Hybrid(w, IndicASR(device) if indic else None)
    voices, rows, done = {}, [], 0
    for d in dialogues:
        code = TTS[d["language"]]
        if code not in voices: voices[code] = vc.MMS(code, device)
        clips = [voices[code].say(t["text"]) for t in d["turns"]]
        ok = [i for i, c in enumerate(clips) if c is not None]
        coded = dict(zip(ok, vc.through_phone([clips[i] for i in ok], procs=procs, seed=done)))
        state, per_w, per_i, used_i = {}, [], [], False
        for i in range(len(d["turns"])):
            texts = asr(coded[i].astype(np.float32) / 32767, state)[0] if i in coded else {}
            per_w.append(texts.get("w", "")); per_i.append(texts.get("i", texts.get("w", ""))); used_i |= "i" in texts
        for name, txts in [("whisper", per_w)] + ([("indic", per_i)] if used_i else []):
            r = json.loads(json.dumps(d)); r["id"] = f"{d['id']}__asr_{name}"; r["script"] = "mixed"; r["asr_stream"] = name
            for t, txt in zip(r["turns"], txts): t["text"], t["entities"] = txt, []
            if any(t["text"].strip() for t in r["turns"]): rows.append(r)
        done += 1
        if done % 10 == 0: print(done, "/", len(dialogues), flush=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "ASR dialogues ->", out)
    return out
