"""Phase 4: rolling time-series fusion. One Fusion object per call; update() once per chunk.

Why not alert on a single window: a real delivery rider and a scammer both say 'tell me the OTP'. A scam
call shows SEVERAL different tactics (authority + credential + urgency ...) building up over time, and the
victim often starts complying. So: smooth the per-chunk risk, remember the peak, count distinct intents seen
in the call, and escalate safe -> warn -> scam with hysteresis (scam is latched until the call ends)."""
from dataclasses import dataclass
from .intent import INTENTS

# These sentences (and the "why" phrases in engine.py) are translated into Hindi and Punjabi by the Android app by EXACT match: Capstone/PHAROS android/.../Lang.kt (REASONS).
# A reworded sentence still works (it is shown in English); change both together to keep it translated.
SHORT = {"authority_impersonation": "claims to be an official/bank", "financial_coercion": "asks for money or fees",
         "isolation_tactic": "tells you to keep it secret / stay on the line", "urgency_pressure": "pressures you to act now",
         "credential_request": "asks for OTP/PIN/card details", "remote_access_request": "asks you to install an app or share your screen",
         "threat": "threatens arrest, blocking or loss"}


@dataclass
class FusionParams:
    ema: float = 0.5          # smoothing of per-chunk risk
    peak_w: int = 4           # chunks the peak is remembered
    t_warn: float = 0.50
    t_scam: float = 0.70
    intent_p: float = 0.50    # an intent counts as 'seen' when its probability reaches this
    need_intents: int = 2     # distinct tactics required for SCAM
    comp_thr: float = 0.6     # victim-compliance level that escalates a warning to SCAM
    voice_boost: float = 0.15  # added to the score when the caller's voice looks synthetic (weak evidence: never alerts alone)
    voice_warn: float = 1.01   # synthetic-voice level that raises WARN by itself; >1 = off until its false-alarm rate is measured


class Fusion:
    def __init__(self, p=None):
        self.p = p or FusionParams()
        self.m, self.hist, self.seen, self.level, self.latched = 0.0, [], {}, "safe", False

    def update(self, p2, p3, pi, comp=0.0, voice=0.0):
        """p2,p3: P(risk>=2), P(risk==3) for this window; pi: per-intent probabilities; comp: 0..1 victim compliance.
        voice: smoothed P(caller's voice is synthetic) from phase 2a (0 when unavailable). -> (level, score, reasons)"""
        p = self.p
        self.m = p.ema * self.m + (1 - p.ema) * p2
        self.hist.append(p2)
        peak = max(self.hist[-p.peak_w:])
        score = 0.5 * self.m + 0.5 * peak
        score = min(1.0, score + p.voice_boost * max(0.0, voice - 0.5) * 2) if self.m > 0.1 else score  # only amplifies a call that already sounds suspicious
        for name, x in zip(INTENTS, pi):
            if x >= p.intent_p: self.seen[name] = max(self.seen.get(name, 0.0), float(x))
        n = len(self.seen)
        why = [SHORT[k] for k, _ in sorted(self.seen.items(), key=lambda kv: -kv[1])]
        if voice >= 0.8: why.insert(0, "the caller's voice sounds AI-generated")
        if self.latched: lvl = "scam"
        elif (score >= p.t_scam and n >= p.need_intents) or (p3 >= 0.9 and n >= p.need_intents) \
                or (self.level == "warn" and comp >= p.comp_thr and score >= p.t_warn):
            lvl = "scam"
            if comp >= p.comp_thr: why.append("you seem to be following their instructions")
        elif (score >= p.t_warn and n >= 1) or voice >= p.voice_warn: lvl = "warn"
        else: lvl = "warn" if self.level == "warn" and score >= p.t_warn * 0.7 else "safe"  # hysteresis: don't flicker
        self.latched = self.latched or lvl == "scam"
        self.level = lvl
        return lvl, float(score), (why[:3] if lvl != "safe" else [])  # a safe verdict has nothing to explain


def selftest():
    import numpy as np
    z = np.zeros(len(INTENTS)); cred = z.copy(); cred[INTENTS.index("credential_request")] = 0.9
    multi = cred.copy(); multi[INTENTS.index("authority_impersonation")] = 0.8; multi[INTENTS.index("urgency_pressure")] = 0.8
    f = Fusion(); lv = [f.update(0.9, 0.9, cred)[0] for _ in range(4)]
    assert "scam" not in lv, lv                      # one tactic alone (e.g. a delivery rider's OTP) never reaches SCAM
    f = Fusion(); lv = [f.update(p, p, multi)[0] for p in (0.1, 0.9, 0.95, 0.95)]
    assert lv[-1] == "scam" and f.update(0.0, 0.0, z)[0] == "scam", lv   # several tactics -> SCAM, and it is latched
    f = Fusion(FusionParams(need_intents=9)); [f.update(0.8, 0.5, cred) for _ in range(3)]
    assert f.level == "warn" and f.update(0.8, 0.5, cred, comp=0.9)[0] == "scam"  # warned + victim complying -> SCAM
    assert Fusion().update(0.0, 0.0, z) == ("safe", 0.0, [])
    print("fusion selftest ok")


if __name__ == "__main__":
    selftest()
