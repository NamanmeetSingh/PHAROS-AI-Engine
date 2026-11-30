"""The intent committee: the TF-IDF model, the dense-embedding model and any fine-tuned transformers vote, and a stacked meta-learner turns their votes into one answer.

  * Stacked generalisation (Wolpert 1992): for each of the 9 outputs (risk>=2, risk==3, 7 tactics) a logistic regression over the members' LOGITS, trained on out-of-fold
    predictions only (train/train_ensemble.py), so it learns how far to trust each member without ever seeing a member's in-sample fit. A member that does not help gets weight ~0.
  * Disagreement as uncertainty: the spread of the members' risk logits is returned with every prediction and is one input of the meta-learner, so a window on which the
    committee disagrees is not treated like one on which it agrees (the main use is fewer false alarms on look-alike calls).
  * Every member is optional: the engine works with only the TF-IDF model (the previous behaviour), and uses whichever other members' files exist.
  * The members that have logistic heads (TF-IDF, dense, transformer layer) are updated from the user's answers by pharos.online; the meta-learner is fixed offline.
Interface used by the engine: predict_full(norm_windows, raw_windows) -> p2, p3, pi, info(dict: unc, agree, per-member p2)."""
import json, os
import numpy as np

from .online import HEADS

_EPS = 1e-4


def logit(p):
    p = np.clip(p, _EPS, 1 - _EPS); return np.log(p / (1 - p))


def _sig(z): return 1.0 / (1.0 + np.exp(-z))


class Member:
    """name + a model + how to call it. kind: 'tfidf' (normalised windows) | 'raw' (script-preserving windows)"""
    def __init__(self, name, model, kind="raw"): self.name, self.model, self.kind = name, model, kind

    def predict(self, norms, raws, groups=None):
        if self.kind == "tfidf": p2, p3, pi = self.model.predict(norms)
        else: p2, p3, pi = self.model.predict(raws)
        return np.column_stack([p2, p3, pi])        # (n, 9) in HEADS order


class Stacker:
    """per-output logistic regression over member logits (+ their spread). weights: (9, M [+1]), bias (9,)"""
    def __init__(self, n_members, use_unc=True):
        self.M, self.use_unc = n_members, use_unc
        self.W = np.tile(np.r_[np.ones(n_members) / n_members, [0.0] if use_unc else []], (len(HEADS), 1)); self.b = np.zeros(len(HEADS))

    def features(self, P):
        """P: (n, 9, M) member probabilities -> logits (n, 9, M) and the spread of the risk logits (n,)"""
        L = logit(P); return L, L[:, 0, :].std(axis=1)

    def _x(self, L, unc, j):
        X = L[:, j, :]
        return np.c_[X, unc] if self.use_unc else X

    def fit(self, P, Y, C=1.0):
        """P (n, 9, M) out-of-fold member probabilities, Y (n, 9) labels in HEADS order"""
        from sklearn.linear_model import LogisticRegression
        L, unc = self.features(P)
        for j in range(len(HEADS)):
            y = Y[:, j]
            if y.min() == y.max(): continue
            lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(self._x(L, unc, j), y)
            self.W[j], self.b[j] = lr.coef_[0], lr.intercept_[0]
        return self

    def predict(self, P):
        L, unc = self.features(P)
        out = np.stack([_sig(self._x(L, unc, j) @ self.W[j] + self.b[j]) for j in range(len(HEADS))], 1)
        return out, unc

    def to_dict(self): return dict(W=self.W.tolist(), b=self.b.tolist(), use_unc=self.use_unc, M=self.M)

    @classmethod
    def from_dict(cls, d):
        s = cls(d["M"], d["use_unc"]); s.W, s.b = np.array(d["W"]), np.array(d["b"]); return s


class IntentEnsemble:
    def __init__(self, members, stacker=None):
        self.members = list(members)
        self.names = [m.name for m in self.members]
        self.stack = stacker or Stacker(len(self.members))
        self.tfidf = next((m.model for m in self.members if m.kind == "tfidf"), None)
        self.dense = next((m.model for m in self.members if m.name == "dense"), None)

    # -- the surface the engine relies on --------------------------------------------------------
    @property
    def use_l2(self): return bool(self.tfidf is not None and self.tfidf.use_l2)

    def member_probs(self, norms, raws, groups=None):
        return np.stack([m.predict(norms, raws, groups) for m in self.members], axis=2)      # (n, 9, M)

    def predict_full(self, norms, raws=None, groups=None):
        raws = raws if raws is not None else norms
        P = self.member_probs(norms, raws, groups)
        S, unc = self.stack.predict(P)
        agree = (P[:, 0, :] >= 0.5).sum(1)
        return S[:, 0], S[:, 1], S[:, 2:], dict(unc=unc, agree=agree, members={n: P[:, 0, i] for i, n in enumerate(self.names)})

    def predict(self, norms, raws=None, groups=None):
        p2, p3, pi, _ = self.predict_full(norms, raws, groups); return p2, p3, pi

    def nearest_scam(self, text, raw=None):
        """(similarity, known scam window): the dense memory if there is one (it matches meaning across languages), else the TF-IDF memory"""
        if self.dense is not None and raw is not None:
            s, t = self.dense.nearest_scam(raw)
            if s > -1: return s, t
        return self.tfidf.nearest_scam(text) if self.tfidf is not None else (0.0, "")

    def key_phrase(self, text, **kw):
        """occlusion explanation, computed on the TF-IDF member (it is the only one whose input is the word sequence the user sees)"""
        return self.tfidf.key_phrase(text, **kw) if self.tfidf is not None else None

    def add_kb(self, norms, raws, risks, group="live"):
        if self.tfidf is not None: self.tfidf.add_kb(norms, risks, group=group)
        if self.dense is not None: self.dense.add_kb(raws, risks, group=group)

    @property
    def kbtext(self): return self.tfidf.kbtext if self.tfidf is not None else []

    # -- persistence: a directory with ensemble.json (members, stacker, fusion parameters), one file or folder per member and replay.joblib -------------
    def save(self, path, fusion=None, replay=None):
        import joblib
        os.makedirs(path, exist_ok=True); spec = []
        for m in self.members:
            if m.kind == "tfidf": joblib.dump(m.model, os.path.join(path, f"{m.name}.joblib")); spec.append(dict(name=m.name, type="tfidf", path=f"{m.name}.joblib"))
            elif hasattr(m.model, "enc") and hasattr(m.model, "W"): m.model.save(os.path.join(path, m.name)); spec.append(dict(name=m.name, type="transformer", path=m.name))
            else: joblib.dump(m.model, os.path.join(path, f"{m.name}.joblib")); spec.append(dict(name=m.name, type="dense", path=f"{m.name}.joblib"))
        if replay is not None: joblib.dump(replay, os.path.join(path, "replay.joblib"))
        json.dump(dict(members=spec, stack=self.stack.to_dict(), fusion=fusion or {}, has_replay=replay is not None), open(os.path.join(path, "ensemble.json"), "w"), indent=1)

    @classmethod
    def load(cls, path, device=None, skip=()):
        """-> (ensemble, spec dict with 'fusion' and 'replay'). Members that are listed but whose files are missing are skipped, and the stacker is re-fitted to the
        remaining members only if that happens (weights of a missing member cannot be reused): then an equal-weight average of the logits is used."""
        import joblib
        spec = json.load(open(os.path.join(path, "ensemble.json")))
        members, kept = [], []
        for i, s in enumerate(spec["members"]):
            p = os.path.join(path, s["path"])
            if s["name"] in skip or not os.path.exists(p): continue
            if s["type"] == "tfidf": members.append(Member(s["name"], joblib.load(p), "tfidf"))
            elif s["type"] == "transformer":
                from .transformer_intent import TransformerIntent
                members.append(Member(s["name"], TransformerIntent.load(p, device), "raw"))
            else: members.append(Member(s["name"], joblib.load(p), "raw"))
            kept.append(i)
        st = Stacker.from_dict(spec["stack"])
        if len(kept) != len(spec["members"]):
            st = Stacker(len(members), spec["stack"]["use_unc"])           # equal weights over the members that are present
        else: pass
        rp = os.path.join(path, "replay.joblib")
        spec["replay"] = joblib.load(rp) if os.path.exists(rp) else None
        return cls(members, st), spec


def selftest():
    rng = np.random.default_rng(0)
    n = 600; y = (rng.random(n) < 0.4).astype(float)
    good = np.clip(0.5 + (y - 0.5) * 0.7 + rng.normal(0, 0.25, n), 0.02, 0.98)       # an informative member
    bad = np.clip(rng.random(n), 0.02, 0.98)                                           # a useless one
    P = np.zeros((n, 9, 2)); P[:, :, 0] = good[:, None]; P[:, :, 1] = bad[:, None]
    Y = np.tile(y[:, None], (1, 9)); Y[:, 1:] = Y[:, 1:] * (rng.random((n, 8)) < 0.7)
    st = Stacker(2).fit(P[:400], Y[:400])
    assert st.W[0, 0] > 5 * abs(st.W[0, 1]), st.W[0]                                   # trusts the informative member, ignores the useless one
    S, unc = st.predict(P[400:])
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(Y[400:, 0], S[:, 0]) > roc_auc_score(Y[400:, 0], bad[400:]) + 0.2
    d = Stacker.from_dict(st.to_dict()); assert np.allclose(d.predict(P[400:])[0], S)

    class Fake:
        use_l2 = False
        def predict(self, t): return np.full(len(t), .8), np.full(len(t), .3), np.full((len(t), 7), .1)
    e = IntentEnsemble([Member("tfidf", Fake(), "tfidf"), Member("x", Fake(), "raw")], Stacker(2))
    p2, p3, pi, info = e.predict_full(["a b c"], ["a b c"]); assert p2.shape == (1,) and pi.shape == (1, 7) and info["agree"][0] == 2
    # persistence round trip with a real (offline) dense member
    import tempfile
    from .dense import DenseIntent, HashEncoder
    raws = [f"please share the otp {i}" for i in range(20)] + [f"see you at dinner tonight {i}" for i in range(20)]
    risk = [3] * 10 + [2] * 10 + [0] * 20; ints = np.zeros((40, 7), int); ints[:20, 4] = 1
    dn = DenseIntent(HashEncoder(48)).fit(raws, risk, ints, [f"g{i}" for i in range(40)])
    ens = IntentEnsemble([Member("dense", dn, "raw")], Stacker(1))
    d = tempfile.mkdtemp(); ens.save(d, fusion={"t_scam": 0.9}, replay={"x": 1})
    ens2, spec = IntentEnsemble.load(d)
    assert spec["fusion"] == {"t_scam": 0.9} and spec["replay"] == {"x": 1} and ens2.names == ["dense"]
    a, b = ens.predict(["x"], ["share the otp now"])[0], ens2.predict(["x"], ["share the otp now"])[0]
    assert np.allclose(a, b)
    print("ensemble selftest ok")


if __name__ == "__main__":
    selftest()
