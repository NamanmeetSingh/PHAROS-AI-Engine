"""The PHAROS engine: audio chunks in, a verdict per chunk out. Mirrors the 4-phase design:
  phase 1  chunking/VAD (the Android app chunks; ASR's VAD trims silence)
  phase 2a acoustic forensics (voice-clone + urgency; plugged in via `acoustic`, optional)
  phase 2b ASR -> normalise -> L1 keywords -> intent model (L2 retrieval slots in next to the intent model)
  phase 4  rolling fusion with an explanation
Contract with the Android app: one Engine.on_chunk(...) per ChunkSink.onChunk(...); report the verdict with
Verdicts.report(ctx, callId, level, score, reason) when the level changes.

Optional, all off unless their files are given (the engine then behaves exactly as before):
  ensemble_dir : a committee of the TF-IDF model, a dense-embedding model and fine-tuned transformers (pharos.ensemble), combined by a stacked meta-learner
  online_dir   : the intent heads learn from the user's Real scam / False alarm answers (pharos.online); the state lives in this directory
  ner          : an entity tagger (pharos.entities) whose finds ('mentions: AnyDesk (app), HDFC bank (organisation)') are added to an alert's evidence"""
import os, time
from dataclasses import dataclass, field
import numpy as np
from .fusion import Fusion, FusionParams
from .intent import INTENTS, clean_raw, window, window_raw
from .l1 import compliance, risk_from_hits, scan
from .online import scrub
from .prosody import Urgency
from . import vad as _vad
from .text import dedupe_overlap, digit_run, normalize

_ENT_WORD = {"TOOL": "app", "ORG": "organisation", "DOC": "document", "CRED": "credential"}


@dataclass
class Chunk:
    call_id: str
    index: int
    channel: str            # 'remote' | 'local' | 'mixed'
    start_ms: int
    pcm: np.ndarray         # float32 mono 16 kHz


@dataclass
class Verdict:
    call_id: str
    index: int
    level: str              # safe | warn | scam
    score: float
    reason: str
    evidence: list = field(default_factory=list)
    text: str = ""          # what was heard in this chunk (normalised)
    asr_ms: float = 0.0
    nlp_ms: float = 0.0
    end_ms: int = 0         # audio time covered so far
    voice: float = 0.0      # smoothed P(caller's voice is synthetic); 0 when the detector is off
    urgency: float = 0.0    # 0..1: how much more rushed the caller sounds than earlier in the call (explanation only, see prosody.py)
    unc: float = 0.0        # spread of the intent committee's risk logits on the strongest window (0 with a single model)


def cap_evidence(evid, ents, limit=6):
    """at most `limit` lines; what the caller named ("mentions: ...", explanation only) keeps its place however many keyword hits came before it"""
    named = ["mentions: " + ", ".join(f"{t} ({_ENT_WORD[k]})" for t, k in list(ents.values())[:3])] if ents else []
    return list(dict.fromkeys(evid))[:limit - len(named)] + named


class Engine:
    def __init__(self, asr, model_path=None, acoustic=None, policy=None, vad=True, kb_path=None, ensemble_dir=None, online_dir=None, ner=None, device=None, residual=False):
        self.asr, self.acoustic, self.policy = asr, acoustic, policy   # policy: pharos.feedback.Policy (optional threshold personalisation)
        self.vad, self.kb_path, self.ner = vad, kb_path, ner           # vad: phase-1 pruning of chunks without speech; kb_path: windows learned from user feedback
        self.model, self.ens, self.params, self.replay = None, None, FusionParams(), None
        if ensemble_dir and os.path.exists(os.path.join(ensemble_dir, "ensemble.json")):
            from .ensemble import IntentEnsemble
            self.ens, spec = IntentEnsemble.load(ensemble_dir, device)
            self.model, self.replay = self.ens.tfidf, spec.get("replay")
            if spec.get("fusion"): self.params = FusionParams(**spec["fusion"])
        elif model_path and os.path.exists(model_path):
            import joblib
            b = joblib.load(model_path)
            self.model, self.params, self.replay = b["model"], FusionParams(**b["fusion"]), b.get("replay")
        self.calls, self.recent, self.learned, self._learned = {}, {}, [], []
        if self.model is not None and kb_path and os.path.exists(kb_path):
            import json
            self.learned = json.load(open(kb_path, encoding="utf-8"))
            if self.learned: self._add_kb([x["t"] for x in self.learned], [x.get("tr", x["t"]) for x in self.learned], [x["r"] for x in self.learned], "live:restored")
        self.online, self.last_online = None, None
        if online_dir and self.model is not None and self.replay is not None:
            from .online import OnlineConfig, OnlineLearner, ReplayMemory, TfidfMember
            if residual: self.model.add_residual()          # hashed online-only block: lets a word outside the fixed vocabulary get a weight
            members = [TfidfMember(self.model)]
            if self.ens is not None:
                from .dense import DenseMember
                from .transformer_intent import TransformerMember
                for m in self.ens.members:
                    if m.kind == "tfidf": continue
                    members.append(TransformerMember(m.model, m.name) if hasattr(m.model, "W") else DenseMember(m.model))
            self.online = OnlineLearner(members, ReplayMemory.from_dict(self.replay), OnlineConfig(), state_dir=online_dir)

    # ------------------------------------------------------------------------------------------ helpers
    def _add_kb(self, norms, raws, risks, group):
        if self.ens is not None: self.ens.add_kb(norms, raws, risks, group)
        elif self.model is not None: self.model.add_kb(norms, risks, group=group)

    @property
    def scorer(self): return self.ens if self.ens is not None else self.model

    def status(self):
        """what is loaded: shown in /v1/health to a caller with the token"""
        return dict(intent_members=self.ens.names if self.ens is not None else (["tfidf"] if self.model is not None else []), entities=self.ner is not None,
                    online=self.online.status() if self.online is not None else None, learned_windows=len(self.learned))

    def start_call(self, call_id):
        # turns/tail are per ASR stream: one stream for plain Whisper, two (Indic + Whisper) for Hindi/Punjabi calls
        arm = self.policy.pick() if self.policy else "balanced"
        params = self.policy.params(self.params, arm) if self.policy else self.params
        self.calls[call_id] = dict(turns={}, tail={}, rturns={}, rtail={}, fusion=Fusion(params), view="split", asr={}, voice=None, arm=arm, urg=Urgency(),
                                 last=("safe", 0.0, "", [], 0.0, 0.0), wins=[], ents={}, unc=0.0)

    def end_call(self, call_id):
        st = self.calls.pop(call_id, None)
        if st:
            self.recent[call_id] = st["wins"]
            for old in list(self.recent)[:-30]: self.recent.pop(old)          # only recent calls can still receive feedback
        if st and self.policy: self.policy.note(call_id, st["arm"], st["fusion"].level)   # so the user's later feedback can be credited to the arm

    def _predict(self, win, winr):
        """-> P(risk>=2), P(risk==3), per-intent probabilities, committee spread"""
        if self.ens is not None:
            p2, p3, pi, info = self.ens.predict_full([win], [winr])
            return float(p2[0]), float(p3[0]), pi[0], float(info["unc"][0])
        if self.model is not None:
            p2, p3, pi = (a[0] for a in self.model.predict([win]))
            return float(p2), float(p3), pi, 0.0
        _, by, _ = scan(win)  # no model file: L1-only fallback
        r = risk_from_hits(by)
        return (r >= 2) * 0.8, (r >= 3) * 0.8, np.array([by.get(i, 0) / 3 for i in INTENTS]), 0.0

    def on_chunk(self, ch: Chunk, overlap_ms=0) -> Verdict:
        st = self.calls[ch.call_id]
        if ch.channel == "mixed": st["view"] = "mixed"
        end_ms = ch.start_ms + int(len(ch.pcm) / 16)
        if self.vad:                                                     # phase 1: no speech in this chunk -> nothing to analyse, the verdict is unchanged
            t = time.perf_counter()
            if _vad.speech_seconds(ch.pcm) < _vad.MIN_SPEECH_S:
                lvl, score, reason, evid, voice, urg = st["last"]
                return Verdict(ch.call_id, ch.index, lvl, score, reason, evid, "", 0.0, (time.perf_counter() - t) * 1000, end_ms, voice, urg, st["unc"])
        t0 = time.perf_counter()
        raw, lang, _ = self.asr(ch.pcm, st["asr"])
        asr_ms = getattr(self.asr, "last_ms", None) or (time.perf_counter() - t0) * 1000
        streams = raw if isinstance(raw, dict) else {"w": raw}
        t1 = time.perf_counter()
        p2 = p3 = comp = unc = 0.0
        pi = np.zeros(len(INTENTS)); evid = []; shown = ""; best = (-1.0, "", "")
        for name, rawtext in streams.items():
            text = normalize(rawtext)
            tail = st["tail"].setdefault(name, {})
            if overlap_ms and text: text = dedupe_overlap(tail.get(ch.channel, ""), text)
            if text: tail[ch.channel] = text
            turns = st["turns"].setdefault(name, [])
            if text: turns.append((ch.channel if ch.channel != "mixed" else "remote", text))
            rtext = clean_raw(rawtext)                                   # the same, script-preserving, for the dense and transformer members
            rtail = st["rtail"].setdefault(name, {})
            if overlap_ms and rtext: rtext = dedupe_overlap(rtail.get(ch.channel, ""), rtext)
            if rtext: rtail[ch.channel] = rtext
            rturns = st["rturns"].setdefault(name, [])
            if rtext: rturns.append((ch.channel if ch.channel != "mixed" else "remote", rtext))
            shown = shown or text
            win, winr = window(turns, st["view"]), window_raw(rturns, st["view"])
            if not win: continue
            a2, a3, ai, au = self._predict(win, winr)     # each stream is scored on its own; the strongest reading wins
            if a2 > best[0]: best = (a2, win, winr)
            p2, p3, pi, unc = max(p2, a2), max(p3, a3), np.maximum(pi, ai), max(unc, au)
            if ch.channel == "local": comp = max(comp, compliance(text, digit_run(rawtext)))
            hits, _, _ = scan(" ".join(t for s, t in turns[-3:] if s != "local"))
            evid += [h[2] for h in hits if h[1] >= 2]
            if self.model is not None and self.model.use_l2:  # L2: the nearest known scam call, as the explanation
                sim, kb = self.ens.nearest_scam(win, winr) if self.ens is not None else self.model.nearest_scam(win)
                if sim >= 0.5: evid.append(f"sounds like a known scam: \"...{' '.join(kb.split()[-10:])}\" ({sim:.2f})")
            if self.ner is not None and ch.channel != "local" and rawtext:    # who the caller says they are, which app they want installed ...
                try:
                    for e in self.ner.tag(rawtext):
                        if e["type"] in _ENT_WORD: st["ents"].setdefault((normalize(e["text"]) or e["text"].lower()), (e["text"], e["type"]))
                except Exception: pass
        st["unc"] = unc
        voice = 0.0
        if self.acoustic is not None and ch.channel != "local":   # phase 2a: is the OTHER party's voice synthetic? (smoothed over the call)
            r = self.acoustic.score(ch.pcm)
            if r is not None:
                ps = self.acoustic.p_spoof(r[0]); st["voice"] = 0.7 * (st["voice"] or 0.0) + 0.3 * ps   # starts at 0: one odd chunk never labels a caller, about 4 in a row do
            voice = st["voice"] or 0.0
        urg, urg_why = 0.0, ""
        if ch.channel != "local": urg, urg_why = st["urg"].update(ch.pcm)   # phase 2a: pressure in the caller's delivery, vs their own baseline
        level, score, why = st["fusion"].update(p2, p3, pi, comp, voice)
        if level != "safe" and urg_why: evid.append(urg_why)              # explains an alert; it does not raise one (no validation data yet)
        if self.model is not None and level != "safe" and best[0] >= 0.5 and (kp := self.scorer.key_phrase(best[1])):
            evid.insert(0, f'based on: "{kp}"')                                # explainability: the words the score leans on (occlusion)
        evid = cap_evidence(sorted(evid, key=lambda e: e.startswith("sounds like")), st["ents"] if level != "safe" else {})
        if best[1]: st["wins"].append((best[1], best[2], best[0]))        # (normalised window, raw window, P(risk>=2)): what a later user answer teaches from
        st["last"] = (level, score, "; ".join(why), evid, voice, urg)
        nlp_ms = (time.perf_counter() - t1) * 1000
        return Verdict(ch.call_id, ch.index, level, score, "; ".join(why), evid, shown, asr_ms, nlp_ms, end_ms, voice, urg, unc)

    def learn(self, call_id, label, keep=6):
        """The user's verdict on a finished call ('scam' | 'safe').
        1. the intent heads are updated (pharos.online: replay + L2-SP + validation gate; only when an online_dir was given),
        2. the retrieval knowledge base grows: a confirmed scam adds its most suspicious windows as known scams, a false alarm adds the windows that fooled the engine
           as known benign. Saved to kb_path, so it survives a restart. -> number of windows added to the knowledge base."""
        wins = self.recent.get(call_id)
        if not wins or self.model is None or label not in ("scam", "safe") or call_id in self._learned: return 0     # a call teaches once, however often the button is pressed
        self._learned.append(call_id); self._learned = self._learned[-300:]
        if self.online is not None:
            try: self.last_online = self.online.feedback(call_id, label, wins)
            except Exception as e:                                          # a failed update must never break the answer path
                print(f"[online] update failed: {type(e).__name__}: {e}", flush=True); self.last_online = dict(ok=False, reason=str(e))
        top = sorted(wins, key=lambda w: -w[2])[:keep]
        add = [(scrub(n), scrub(r), 2 if label == "scam" else 0) for n, r, _ in top]   # numbers (OTPs, card and phone numbers) are never kept
        self._add_kb([a for a, _, _ in add], [b for _, b, _ in add], [c for _, _, c in add], f"live:{call_id}")
        self.learned += [{"t": a, "tr": b, "r": c} for a, b, c in add]
        if self.kb_path:
            import json
            os.makedirs(os.path.dirname(os.path.abspath(self.kb_path)), exist_ok=True)
            json.dump(self.learned[-2000:], open(self.kb_path, "w", encoding="utf-8"), ensure_ascii=False)
        return len(add)


def selftest():
    many = [f"hit {i}" for i in range(9)] + ["hit 0"]
    assert cap_evidence(many, {}) == [f"hit {i}" for i in range(6)]
    assert cap_evidence(many, {"anydesk": ("AnyDesk", "TOOL")}) == [f"hit {i}" for i in range(5)] + ["mentions: AnyDesk (app)"]
    """No audio, no GPU: a scripted ASR drives the engine. Checks the verdict, the explanation, the VAD prune and the feedback -> knowledge-base loop."""
    import tempfile
    mp = os.path.join(os.path.dirname(__file__), "..", "models", "intent.joblib")
    if not os.path.exists(mp): print("engine selftest skipped (no models/intent.joblib)"); return
    script = iter(["hello sir i am calling from the bank security department",
                   "we detected unusual activity and your account will be blocked today",
                   "please tell me the verification code you receive on your phone right away"])
    asr = lambda pcm, state: ({"w": next(script)}, "en", 1.0)
    kb = os.path.join(tempfile.mkdtemp(), "kb.json")
    eng = Engine(asr, mp, vad=False, kb_path=kb); eng.start_call("c")
    noise = np.zeros(80000, np.float32)
    v = [eng.on_chunk(Chunk("c", i, "remote", i * 5000, noise)) for i in range(3)]
    assert v[-1].level != "safe" and any(e.startswith("based on") for e in v[-1].evidence), v[-1]
    eng.end_call("c")
    n0 = len(eng.model.kbtext)
    assert eng.learn("c", "scam") > 0 and len(eng.model.kbtext) > n0              # a confirmed scam joins the knowledge base ...
    eng2 = Engine(asr, mp, vad=False, kb_path=kb)                                  # ... and is still there after a restart
    assert len(eng2.model.kbtext) > n0
    eng3 = Engine(asr, mp, vad=True); eng3.start_call("q")
    assert eng3.on_chunk(Chunk("q", 0, "remote", 0, np.zeros(80000, np.float32))).text == ""   # silence is pruned before ASR
    print("engine selftest ok")


if __name__ == "__main__":
    selftest()
