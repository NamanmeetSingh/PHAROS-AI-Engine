"""Reinforcement-learning box of the design, kept deliberately small: per-deployment threshold personalisation.

Three fusion presets (cautious / balanced / sensitive) are the arms of a Thompson-sampling bandit. Each call runs under one arm
(sampled from per-arm Beta posteriors); when the user later says "that was a scam" / "false alarm", the arm earns a graded reward:
    scam call:   reached SCAM 1.0, only WARN 0.5, stayed safe 0.0         safe call: stayed safe 1.0, WARN 0.5, SCAM 0.0
A user who mostly gets benign calls drifts to the cautious arm (fewer false alarms), one who is targeted often drifts to the sensitive arm.
It needs dozens of labelled calls to matter; with a handful it just behaves like 'balanced'. State is a small JSON file."""
import json, os, random
from dataclasses import replace
from .fusion import FusionParams

ARMS = {"cautious": (0.10, 0.05), "balanced": (0.0, 0.0), "sensitive": (-0.10, -0.05)}   # (t_warn, t_scam) offsets


class Policy:
    def __init__(self, path=None, seed=None):
        self.path, self.rng = path, random.Random(seed)
        self.ab = {k: [1.0, 1.0] for k in ARMS}      # Beta(1,1) priors
        self.calls = {}                              # call id -> [arm, final level], kept so feedback can arrive after the call ended
        if path and os.path.exists(path):
            d = json.load(open(path, encoding="utf-8")); self.ab, self.calls = d["ab"], d.get("calls", {})

    def pick(self):
        return max(self.ab, key=lambda k: self.rng.betavariate(*self.ab[k]))

    @staticmethod
    def params(base: FusionParams, arm):
        dw, ds = ARMS[arm]
        return replace(base, t_warn=min(0.95, max(0.2, base.t_warn + dw)), t_scam=min(0.97, max(0.4, base.t_scam + ds)))

    def note(self, call, arm, level):
        self.calls[call] = [arm, level]
        for k in list(self.calls)[:-200]: del self.calls[k]   # keep the last 200 calls
        self.save()

    def feedback(self, call, label):
        """label: 'scam' | 'safe'. -> (arm, reward) or None for an unknown call."""
        if call not in self.calls or label not in ("scam", "safe"): return None
        arm, level = self.calls.pop(call)         # a call is credited once, however often the button is pressed
        r = {"scam": {"scam": 1.0, "warn": 0.5, "safe": 0.0}, "safe": {"safe": 1.0, "warn": 0.5, "scam": 0.0}}[label][level]
        self.ab[arm][0] += r; self.ab[arm][1] += 1 - r
        self.save()
        return arm, r

    def save(self):
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            json.dump({"ab": self.ab, "calls": self.calls}, open(self.path, "w", encoding="utf-8"))


def selftest():
    """Simulated users: arm outcomes follow how the thresholds change what the engine does."""
    outcome = {  # (call kind, arm) -> level the engine ends at
        ("benign", "cautious"): "safe", ("benign", "balanced"): "warn", ("benign", "sensitive"): "scam",
        ("scam", "cautious"): "safe", ("scam", "balanced"): "warn", ("scam", "sensitive"): "scam"}
    for p_scam, want in ((0.05, "cautious"), (0.8, "sensitive")):   # mostly benign calls vs mostly scam calls
        pol, rng, picks = Policy(seed=1), random.Random(2), []
        for i in range(300):
            kind = "scam" if rng.random() < p_scam else "benign"
            arm = pol.pick(); picks.append(arm)
            pol.note(f"c{i}", arm, outcome[(kind, arm)]); pol.feedback(f"c{i}", "scam" if kind == "scam" else "safe")
        assert picks[-100:].count(want) > 55, (p_scam, {a: picks[-100:].count(a) for a in ARMS})
    assert Policy.params(FusionParams(), "cautious").t_warn > FusionParams().t_warn
    assert Policy().feedback("nope", "scam") is None
    print("feedback selftest ok")


if __name__ == "__main__":
    selftest()
