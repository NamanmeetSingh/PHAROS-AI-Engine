"""Learning on the go: the weights of the intent heads change from the user's "Real scam" / "False alarm" answers.

Why this is more than 'append to a list': every head of every online-capable member (the TF-IDF model, the dense-embedding heads, the
fine-tuned transformer's head) is a logistic head  p = sigmoid(w.x + b).  One user verdict becomes a small set of labelled windows and the
head is re-fitted, warm-started, on   feedback windows  +  replayed training windows  with a penalty that pulls the weights back towards the
offline-trained ones:

    minimise   (1/N) sum_i s_i * logloss(y_i, sigmoid(w.x_i + b))  +  (lam/2) * ( |w - w0|^2 + |b - b0|^2 )          (L2-SP, Li et al. 2018)

Safeguards, because a single user can be wrong, malicious or unlucky and a stream of updates can wreck a model:
  * experience replay    : every update also contains windows of the original training data, class-balanced, so old behaviour is rehearsed;
  * trust region         : |w - w0| <= kappa * |w0| and |b - b0| <= bias_max, so no sequence of answers can move a head arbitrarily far;
  * validation gate      : the candidate is scored on an ANCHOR set (training windows never used for replay) and rejected, after one back-tracking
                           step, if the anchor loss rises, the anchor false-positive rate rises or the anchor recall falls beyond a tolerance;
  * evidence weighting   : a false alarm is strong evidence (every window is benign, the windows that raised the alert are hard negatives);
                           a confirmed scam labels only its most suspicious windows, and intent labels only where the rules or the model already
                           see the intent (weak supervision: nothing is invented);
  * rate limit, versioning and rollback: each accepted update is a numbered snapshot, kept on disk, restorable with rollback().

What is NOT updated online: the TF-IDF vocabularies and the transformer encoders (a new word cannot enter a fixed vocabulary; fine-tuning an encoder on a
handful of calls is unstable). `train/retrain_from_feedback.py` is the offline path for the vocabulary (it consumes the stored, digit-scrubbed feedback windows); encoders are retrained with notebook 07.
Evaluation: `train/simulate_online.py` (prequential test-then-train stream against a frozen model, with label noise)."""
import hashlib, json, os, random, re, threading, time
from dataclasses import dataclass, field, asdict
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

from .intent import INTENTS
from .l1 import risk_from_hits, scan
from .text import normalize

HEADS = ["risk2", "risk3"] + INTENTS          # column order of the label matrices
_SCRUB = re.compile(r"(?:\d[\s-]*){3,}")


def scrub(t):
    """digits (OTPs, card and phone numbers) are never stored"""
    return _SCRUB.sub("<num> ", t)


def _sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


@dataclass
class OnlineConfig:
    lam: float = 2.0            # pull towards the offline weights for the big n-gram blocks (larger = more conservative); chosen on fold 0 of train/simulate_online.py (0.1 / 0.5 / 2.0 tried)
    lam_small: float = 0.1      # ... for the few high-signal columns (rule hits, retrieval similarities): they may move, a handful of numbers cannot memorise a call
    lam_res: float = 0.3        # ... for the online-only hashed block (starts at 0, must be free to grow)
    replay_ratio: float = 12.0  # replay windows per feedback window (4 / 12 tried)
    top_k: int = 6              # windows of a confirmed scam call that receive a positive label
    easy_neg_max: int = 4       # windows of a false-alarm call that were scored low anyway (kept as easy negatives)
    w_hard_neg: float = 3.0     # a window that raised an alert in a call the user calls benign
    w_easy_neg: float = 1.0
    w_pos: float = 2.0
    w_pos_missed: float = 3.0   # a scam window the model scored low (the engine missed it)
    hard_thr: float = 0.35      # p2 above this in a false-alarm call = hard negative
    kappa: float = 0.5          # trust region radius relative to |w0|
    bias_max: float = 1.5
    maxiter: int = 80
    gate_loss: float = 0.03     # tolerated rise of the anchor log-loss
    gate_fpr: float = 0.01      # tolerated rise of the anchor false-positive rate at 0.5
    gate_tpr: float = 0.02      # tolerated fall of the anchor recall at 0.5
    max_per_hour: int = 120
    min_head_samples: int = 2   # labelled feedback windows a head needs before it is touched
    keep_versions: int = 30
    anchor_refresh: int = 8     # anchor features are recomputed every this many updates (the gate compares old and new weights on the SAME features, so a stale cache cannot bias it)
    gate: bool = True           # off only for the ablation study
    seed: int = 0


# --------------------------------------------------------------------------------------------- replay memory
class ReplayMemory:
    """Training windows kept for rehearsal (rows of the replay part) and for the validation gate (rows of the anchor part, never replayed).
    texts: Roman-normalised window; raws: script-preserving window (for the transformer / dense members); Y/M: (n, 9) labels and masks in HEADS order."""
    def __init__(self, texts, raws, Y, M, groups, is_anchor, hard=None):
        self.texts, self.raws, self.groups = list(texts), list(raws), list(groups)
        self.Y, self.M, self.is_anchor = np.asarray(Y, float), np.asarray(M, bool), np.asarray(is_anchor, bool)
        self.hard = np.zeros(len(self.texts), bool) if hard is None else np.asarray(hard, bool)

    def __len__(self): return len(self.texts)

    @classmethod
    def from_rows(cls, rows, keep=4000, anchor_frac=0.2, seed=0):
        """rows: dicts with x (normalised), xr (raw, optional), risk (0-3), ints (7 0/1), fam (group), hard (optional). Anchor rows are chosen by GROUP so an
        anchor window never has a near twin in the replay part. Both parts are sub-sampled stratified by risk class."""
        rng = random.Random(seed)
        fams = sorted({r["fam"] for r in rows}); rng.shuffle(fams)
        anchor_f = set(fams[:max(1, int(len(fams) * anchor_frac))])
        by = {}
        for r in rows: by.setdefault((r["fam"] in anchor_f, min(r["risk"], 3)), []).append(r)
        chosen = []
        for (is_a, _), rs in by.items():
            share = len(rs) / len(rows); n = max(1, int(round(keep * share)))
            rng.shuffle(rs); chosen += [(is_a, r) for r in rs[:n]]
        Y, M = [], []
        for _, r in chosen:
            Y.append([float(r["risk"] >= 2), float(r["risk"] >= 3)] + [float(v) for v in r["ints"]]); M.append([True] * 9)
        return cls([r["x"] for _, r in chosen], [r.get("xr", r["x"]) for _, r in chosen], Y, M, [r["fam"] for _, r in chosen],
                   [a for a, _ in chosen], [bool(r.get("hard", False)) for _, r in chosen])

    def sample(self, n, rng):
        idx = np.flatnonzero(~self.is_anchor)
        if len(idx) == 0: return idx
        p = np.where(self.hard[idx], 2.0, 1.0); p /= p.sum()          # hard negatives are rehearsed twice as often
        return rng.choice(idx, size=min(n, len(idx)), replace=False, p=p) if n < len(idx) else idx

    def anchor_idx(self): return np.flatnonzero(self.is_anchor)

    def to_dict(self):
        return dict(texts=self.texts, raws=self.raws, Y=self.Y, M=self.M, groups=self.groups, is_anchor=self.is_anchor, hard=self.hard)

    @classmethod
    def from_dict(cls, d): return cls(d["texts"], d["raws"], d["Y"], d["M"], d["groups"], d["is_anchor"], d.get("hard"))


# ------------------------------------------------------------------------------------------------- members
class LinearMember:
    """One online-capable model. Subclasses supply head access and features."""
    name = "member"

    def heads(self):                  # -> list of (head index in HEADS, w, b) for every head that exists
        raise NotImplementedError

    def set_head(self, j, w, b):      # replace atomically
        raise NotImplementedError

    def features(self, texts, raws, groups):
        raise NotImplementedError

    def lam_vector(self, d, cfg):     # per-column strength of the pull towards the offline weights (scalar by default)
        return cfg.lam


class TfidfMember(LinearMember):
    """The shipped TF-IDF + L1 + L2 logistic model (pharos.intent.IntentModel)."""
    name = "tfidf"

    def __init__(self, model): self.m = model

    def _head_obj(self, j):
        return self.m.h2 if j == 0 else self.m.h3 if j == 1 else self.m.hi[j - 2]

    def heads(self):
        out = []
        for j in range(len(HEADS)):
            h = self._head_obj(j)
            if h is not None: out.append((j, h.coef_[0].astype(np.float64).copy(), float(h.intercept_[0])))
        return out

    def set_head(self, j, w, b):
        h = self._head_obj(j)
        h.coef_ = w.reshape(1, -1).astype(h.coef_.dtype, copy=False); h.intercept_ = np.array([b], dtype=h.intercept_.dtype)

    def features(self, texts, raws, groups):
        return self.m._X(texts, groups=np.asarray(groups, dtype=object))

    def lam_vector(self, d, cfg):
        """columns: [word n-grams | char n-grams | rule + retrieval features | hashed online block]"""
        n_big = len(self.m.w.vocabulary_) + len(self.m.c.vocabulary_)
        n_res = getattr(self.m, "res_n", 0) if getattr(self.m, "use_res", False) else 0
        lam = np.full(d, cfg.lam)
        lam[n_big:d - n_res] = cfg.lam_small
        if n_res: lam[d - n_res:] = cfg.lam_res
        return lam


# ------------------------------------------------------------------------------------------------- the solver
def _refit(X, y, s, w0, b0, w_init, b_init, lam, maxiter, beta=1.0):
    """warm-started L2-SP logistic refit of one head; X (n, d) sparse or dense, s sample weights (sum to n)."""
    n = X.shape[0]; N = float(s.sum()) + 1e-9
    lam_v = np.concatenate([np.broadcast_to(np.asarray(lam, float), w0.shape), [float(np.mean(lam))]])      # per-column prior strength (bias: the mean)

    def f(theta):
        w, b = theta[:-1], theta[-1]
        z = X @ w + b
        loss = float(np.dot(s, np.logaddexp(0, z) - y * z)) / N
        r = (s * (_sig(z) - y)) / N
        g = np.concatenate([np.asarray(X.T @ r).ravel(), [r.sum()]])
        d = np.concatenate([w - w0, [beta * (b - b0)]])
        return loss + 0.5 * float(np.dot(lam_v * d, d)), g + lam_v * d

    res = minimize(f, np.concatenate([w_init, [b_init]]), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
    return res.x[:-1], float(res.x[-1])


def _anchor_metrics(X, y, m, w, b):
    z = X[m] @ w + b; yy = y[m]
    if len(yy) == 0: return dict(loss=0.0, fpr=0.0, tpr=1.0, n=0)
    p = _sig(z); eps = 1e-7
    loss = float(-np.mean(yy * np.log(p + eps) + (1 - yy) * np.log(1 - p + eps)))
    neg, pos = yy < 0.5, yy >= 0.5
    return dict(loss=loss, fpr=float((p[neg] >= 0.5).mean()) if neg.any() else 0.0, tpr=float((p[pos] >= 0.5).mean()) if pos.any() else 1.0, n=int(len(yy)))


def _project(w, b, w0, b0, kappa, bias_max):
    d = w - w0; lim = kappa * (np.linalg.norm(w0) + 1e-9); nd = np.linalg.norm(d)
    if nd > lim: w = w0 + d * (lim / nd)
    return w, float(np.clip(b, b0 - bias_max, b0 + bias_max))


# ------------------------------------------------------------------------------------------ the learner
class OnlineLearner:
    def __init__(self, members, memory, cfg=None, state_dir=None):
        self.members = {m.name: m for m in members}
        self.mem, self.cfg, self.dir = memory, cfg or OnlineConfig(), state_dir
        self.rng = np.random.default_rng(self.cfg.seed)
        self.lock = threading.RLock()
        self.base = {n: {j: (w.copy(), b) for j, w, b in m.heads()} for n, m in self.members.items()}      # w0, b0: the offline-trained weights
        self.fingerprint = hashlib.sha1(b"".join(self.base[n][j][0][:64].tobytes() for n in sorted(self.base) for j in sorted(self.base[n]))).hexdigest()[:12]
        self.version, self.log, self.feedback_rows, self.times, self._anchor_cache = 0, [], [], [], {}
        self.counts = dict(calls=0, accepted=0, rejected=0, skipped=0)
        if state_dir: self._load()

    # ----------------------------------------------------------------- labels from one verdict
    def build_rows(self, label, windows):
        """windows: [(normalised, raw, p2)] of the call. -> list of dict(x, xr, y(9), m(9), s)  (a verdict becomes labelled windows)"""
        c = self.cfg; rows = []
        if not windows: return rows
        if label == "safe":
            scored = sorted(windows, key=lambda w: -w[2])
            hard = [w for w in scored if w[2] >= c.hard_thr][:c.top_k]
            easy = [w for w in scored if w[2] < c.hard_thr][:c.easy_neg_max]
            for w, sw in [(w, c.w_hard_neg) for w in hard] + [(w, c.w_easy_neg) for w in easy]:
                rows.append(dict(x=w[0], xr=w[1], y=np.zeros(9), m=np.ones(9, bool), s=sw))
        elif label == "scam":
            def rule_score(t):
                _, by, _ = scan(t); return risk_from_hits(by) + 0.1 * sum(by.values()), by
            ranked = sorted(windows, key=lambda w: -(w[2] + 0.1 * rule_score(w[0])[0]))[:c.top_k]
            for w in ranked:
                _, by = rule_score(w[0]); y = np.zeros(9); m = np.zeros(9, bool)
                y[0], m[0] = 1.0, True                                                     # risk >= 2: the user says this call is a scam
                if risk_from_hits(by) >= 3: y[1], m[1] = 1.0, True                         # risk 3 only where the rules agree
                for k, name in enumerate(INTENTS):                                         # an intent only where the rules (weight >= 2) already see it
                    if by.get(name, 0) >= 2: y[2 + k], m[2 + k] = 1.0, True
                rows.append(dict(x=w[0], xr=w[1], y=y, m=m, s=c.w_pos_missed if w[2] < 0.5 else c.w_pos))
        return rows

    # ----------------------------------------------------------------- one update
    def feedback(self, call_id, label, windows):
        """-> report dict. label: 'scam' | 'safe'. windows: [(normalised, raw, p2)] recorded by the engine for that call."""
        if label not in ("scam", "safe"): return dict(ok=False, reason="bad label")
        c = self.cfg
        with self.lock:
            now = time.time(); self.times = [t for t in self.times if now - t < 3600]
            if len(self.times) >= c.max_per_hour:
                self.counts["skipped"] += 1; return dict(ok=False, reason="rate limit")
            rows = self.build_rows(label, windows)
            if not rows: self.counts["skipped"] += 1; return dict(ok=False, reason="no windows")
            self.times.append(now); self.counts["calls"] += 1
            grp = [f"live:{call_id}"] * len(rows)
            n_rep = int(min(len(self.mem) - len(self.mem.anchor_idx()), round(c.replay_ratio * len(rows))))
            ridx = self.mem.sample(n_rep, self.rng); aidx = self.mem.anchor_idx()
            texts = [r["x"] for r in rows] + [self.mem.texts[i] for i in ridx]
            raws = [r["xr"] for r in rows] + [self.mem.raws[i] for i in ridx]
            groups = grp + [self.mem.groups[i] for i in ridx]
            Y = np.vstack([np.vstack([r["y"] for r in rows]), self.mem.Y[ridx]]) if len(ridx) else np.vstack([r["y"] for r in rows])
            Mk = np.vstack([np.vstack([r["m"] for r in rows]), self.mem.M[ridx]]) if len(ridx) else np.vstack([r["m"] for r in rows])
            S = np.concatenate([[r["s"] for r in rows], np.ones(len(ridx))])
            nf = len(rows); report = dict(ok=True, call=call_id, label=label, windows=nf, replay=int(len(ridx)), heads={})
            changed = False
            for name, mem in self.members.items():
                X = mem.features(texts, raws, groups)
                Xa = None
                if len(aidx):
                    hit = self._anchor_cache.get(name)
                    if hit is None or self.counts["calls"] - hit[0] >= c.anchor_refresh:
                        hit = (self.counts["calls"], mem.features([self.mem.texts[i] for i in aidx], [self.mem.raws[i] for i in aidx], [self.mem.groups[i] for i in aidx]))
                        self._anchor_cache[name] = hit
                    Xa = hit[1]
                for j, w_cur, b_cur in mem.heads():
                    m = Mk[:, j]
                    if m[:nf].sum() < c.min_head_samples: continue
                    y, s = Y[m, j], S[m].copy()
                    # class balance as in the offline fit (class_weight='balanced'), measured on the replay part, applied to feedback windows too
                    yr = Y[nf:][Mk[nf:, j], j]
                    if len(yr) and 0 < yr.sum() < len(yr):
                        wp, wn = len(yr) / (2.0 * yr.sum()), len(yr) / (2.0 * (len(yr) - yr.sum()))
                        s = s * np.where(y >= 0.5, wp, wn)
                    s = s * (m.sum() / s.sum())
                    w0, b0 = self.base[name][j]
                    cand = _refit(X[m], y, s, w0, b0, w_cur, b_cur, mem.lam_vector(len(w0), c), c.maxiter)
                    cand = _project(*cand, w0, b0, c.kappa, c.bias_max)
                    verdict = self._gate(Xa, aidx, j, (w_cur, b_cur), cand, X[:nf][Mk[:nf, j]], Y[:nf][Mk[:nf, j], j])
                    if not verdict["ok"]:                                           # one back-tracking step: half way
                        half = _project(w_cur + 0.5 * (cand[0] - w_cur), b_cur + 0.5 * (cand[1] - b_cur), w0, b0, c.kappa, c.bias_max)
                        v2 = self._gate(Xa, aidx, j, (w_cur, b_cur), half, X[:nf][Mk[:nf, j]], Y[:nf][Mk[:nf, j], j])
                        if v2["ok"]: cand, verdict = half, dict(v2, halved=True)
                    if verdict["ok"]:
                        mem.set_head(j, cand[0], cand[1]); changed = True; self.counts["accepted"] += 1
                    else: self.counts["rejected"] += 1
                    report["heads"][f"{name}/{HEADS[j]}"] = verdict
            if changed:
                self.version += 1
                self._snapshot()
            report["version"] = self.version
            self.feedback_rows += [dict(t=scrub(r["x"]), tr=scrub(r["xr"]), y=r["y"].tolist(), m=r["m"].tolist(), s=r["s"], call=hashlib.sha1(call_id.encode()).hexdigest()[:8], label=label) for r in rows]
            self.feedback_rows = self.feedback_rows[-3000:]
            self.log.append(dict(time=int(now), call=hashlib.sha1(call_id.encode()).hexdigest()[:8], label=label, windows=nf, version=self.version,
                                 accepted=sum(1 for v in report["heads"].values() if v["ok"]), rejected=sum(1 for v in report["heads"].values() if not v["ok"])))
            self.log = self.log[-500:]
            self._save()
            return report

    def _gate(self, Xa, aidx, j, cur, cand, Xf, yf):
        """the candidate must not hurt the anchor set and must fit the feedback better than the current weights"""
        c = self.cfg
        zc = Xf @ cur[0] + cur[1]; zn = Xf @ cand[0] + cand[1]
        ll = lambda z: float(np.mean(np.logaddexp(0, z) - yf * z)) if len(yf) else 0.0
        out = dict(ok=True, feedback_loss=(round(ll(zc), 4), round(ll(zn), 4)), step=round(float(np.linalg.norm(cand[0] - cur[0])), 4))
        if len(yf) and ll(zn) >= ll(zc) - 1e-6: return dict(out, ok=False, why="no gain on the feedback")
        if not c.gate: return out
        if Xa is not None and len(aidx):
            m = self.mem.M[aidx, j]; y = self.mem.Y[aidx, j]
            a0, a1 = _anchor_metrics(Xa, y, m, *cur), _anchor_metrics(Xa, y, m, *cand)
            out["anchor"] = dict(loss=(round(a0["loss"], 4), round(a1["loss"], 4)), fpr=(round(a0["fpr"], 4), round(a1["fpr"], 4)), tpr=(round(a0["tpr"], 4), round(a1["tpr"], 4)))
            if a1["loss"] > a0["loss"] + c.gate_loss: return dict(out, ok=False, why="anchor loss")
            if a1["fpr"] > a0["fpr"] + c.gate_fpr: return dict(out, ok=False, why="anchor false positives")
            if a1["tpr"] < a0["tpr"] - c.gate_tpr: return dict(out, ok=False, why="anchor recall")
        return out

    # ----------------------------------------------------------------- versions, persistence
    def _weights(self):
        return {n: {j: (w, b) for j, w, b in m.heads()} for n, m in self.members.items()}

    def _snapshot(self):
        if not self.dir: return
        import joblib
        os.makedirs(self.dir, exist_ok=True)
        joblib.dump(self._weights(), os.path.join(self.dir, f"v{self.version}.joblib"))
        for f in sorted((f for f in os.listdir(self.dir) if re.fullmatch(r"v\d+\.joblib", f)), key=lambda f: int(f[1:-7]))[:-self.cfg.keep_versions]:
            os.remove(os.path.join(self.dir, f))

    def _apply(self, weights):
        for n, hs in weights.items():
            if n in self.members:
                for j, (w, b) in hs.items(): self.members[n].set_head(int(j), np.asarray(w), float(b))

    def rollback(self, to=0):
        """to=0: the offline weights; otherwise a stored version"""
        with self.lock:
            if to == 0: self._apply(self.base)
            else:
                import joblib
                self._apply(joblib.load(os.path.join(self.dir, f"v{to}.joblib")))
            self.version = to; self._save(); return self.version

    def _save(self):
        if not self.dir: return
        import joblib
        os.makedirs(self.dir, exist_ok=True)
        tmp = os.path.join(self.dir, "state.tmp")
        joblib.dump(dict(fingerprint=self.fingerprint, version=self.version, counts=self.counts, log=self.log, feedback_rows=self.feedback_rows, weights=self._weights()), tmp)
        os.replace(tmp, os.path.join(self.dir, "state.joblib"))

    def _load(self):
        f = os.path.join(self.dir, "state.joblib")
        if not os.path.exists(f): return
        import joblib
        d = joblib.load(f)
        if d.get("fingerprint") != self.fingerprint: return          # state of a different base model: ignored
        self.version, self.counts, self.log, self.feedback_rows = d["version"], d["counts"], d["log"], d["feedback_rows"]
        self._apply(d["weights"])

    def status(self):
        drift = {}
        for n, hs in self._weights().items():
            for j, (w, b) in hs.items():
                w0, b0 = self.base[n][j]; drift[f"{n}/{HEADS[j]}"] = round(float(np.linalg.norm(w - w0) / (np.linalg.norm(w0) + 1e-9)), 4)
        return dict(version=self.version, **self.counts, drift=drift, stored_windows=len(self.feedback_rows))


# ---------------------------------------------------------------------------------------------- self-test
def selftest():
    """Synthetic problem: the offline model has a blind spot (a feature group it never saw); feedback must fix it without wrecking the rest,
    a stream of WRONG labels must be absorbed by the trust region / gate, and rollback must restore the base."""
    rng = np.random.default_rng(0)
    d = 60

    class Toy(LinearMember):
        name = "toy"
        def __init__(self, w, b): self.w, self.b = w, b
        def heads(self): return [(0, self.w.copy(), self.b)]
        def set_head(self, j, w, b): self.w, self.b = w.copy(), b
        def features(self, texts, raws, groups): return np.array([np.fromstring(t, sep=",") for t in texts])

    def make(n, blind=False):
        X = rng.normal(size=(n, d)); true_w = np.zeros(d); true_w[:5] = 2.0; true_w[5:8] = -1.5
        if blind: X[:, 8] = rng.normal(2.5, 0.5, n)                       # a feature seen only in feedback
        y = ((X @ true_w + (-3.0 * (X[:, 8] > 1.5)) if blind else X @ true_w) > 0).astype(float)
        return X, y
    ser = lambda X: [",".join(f"{v:.5f}" for v in r) for r in X]
    from sklearn.linear_model import LogisticRegression
    Xt, yt = make(2000); lr = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000).fit(Xt, yt)
    w0 = np.r_[lr.coef_[0], lr.intercept_]
    toy = Toy(w0[:-1].copy(), float(w0[-1]))
    rows = [dict(x=t, xr=t, risk=int(y) * 2, ints=[0] * 7, fam=f"f{i % 40}") for i, (t, y) in enumerate(zip(ser(Xt), yt))]
    mem = ReplayMemory.from_rows(rows, keep=1500, seed=1)
    cfg = OnlineConfig(lam=0.2, kappa=0.8, replay_ratio=8.0)
    L = OnlineLearner([toy], mem, cfg)
    Xb, yb = make(400, blind=True); acc = lambda X, y: float((((X @ toy.w + toy.b) > 0) == (y > 0.5)).mean())
    before = acc(Xb, yb)
    # a 'false alarm' stream: benign calls that contain the blind feature and are mis-scored as scams
    for k in range(25):
        idx = np.flatnonzero((yb == 0) & ((Xb @ toy.w + toy.b) > 0))[:6]
        if len(idx) == 0: break
        wins = [(ser(Xb[i:i + 1])[0], ser(Xb[i:i + 1])[0], float(_sig(Xb[i] @ toy.w + toy.b))) for i in idx]
        L.feedback(f"c{k}", "safe", wins)
    after = acc(Xb, yb); Xc, yc = make(1000)
    assert after > before + 0.05, (before, after)                                       # the blind spot is fixed ...
    assert acc(Xc, yc) > 0.9 * float((((Xc @ w0[:-1] + w0[-1]) > 0) == (yc > 0.5)).mean()), "forgot the original task"   # ... without forgetting
    st = L.status(); assert st["accepted"] > 0 and max(st["drift"].values()) <= cfg.kappa + 1e-6, st    # bounded drift
    # poisoning: 40 wrong labels (scam windows told to be benign) must not move the head beyond the trust region
    snap = toy.w.copy()
    for k in range(40):
        idx = np.flatnonzero(yb == 1)[:6]
        L.feedback(f"p{k}", "safe", [(ser(Xb[i:i + 1])[0], ser(Xb[i:i + 1])[0], 0.9) for i in idx])
    assert max(L.status()["drift"].values()) <= cfg.kappa + 1e-6
    assert acc(Xc, yc) > 0.8, acc(Xc, yc)
    L.rollback(0); assert np.allclose(toy.w, w0[:-1]) and abs(toy.b - w0[-1]) < 1e-9
    print("online selftest ok", dict(blind_before=round(before, 3), blind_after=round(after, 3), **{k: v for k, v in st.items() if k != "drift"}))


if __name__ == "__main__":
    selftest()
