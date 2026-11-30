"""Dense semantic memory and a data-light intent model on top of a multilingual sentence encoder (the 'BGE-m3 + vector database' module of the design).

  DenseEncoder   HF encoder (multilingual-e5, BGE-m3, MuRIL ...) -> L2-normalised sentence vectors; mean or CLS pooling; cached; lazy-loaded (never pickled).
  VectorStore    exact cosine search over the stored vectors (a few 10^4 rows: exact search is cheaper and more reliable than an approximate index at this size);
                 rows carry a risk level and a group id so a window can be kept from retrieving its own call; persists to disk; grows from user feedback.
  DenseIntent    three data-light signals on top of the encoder, combined by logistic heads (the same 9 outputs as the TF-IDF model):
                   probe : the window embedding itself (a linear probe on frozen features works with a few thousand examples)
                   kNN   : similarity to the nearest known scam / benign window (leave-call-out while training) - retrieval, no training
                   zero-shot : similarity to hand-written tactic prototypes (pharos.prototypes), best matching span - needs NO labelled data
                 All three can be switched off for the ablation study. The heads are plain logistic heads, so pharos.online updates them from feedback."""
import hashlib, os, re
import numpy as np

from .online import HEADS, LinearMember
from .prototypes import INTENT_ORDER, PROTOTYPES

PRESETS = {
    "e5-small": dict(model="intfloat/multilingual-e5-small", pooling="mean", prefix="query: "),
    "e5-base": dict(model="intfloat/multilingual-e5-base", pooling="mean", prefix="query: "),
    "bge-m3": dict(model="BAAI/bge-m3", pooling="cls", prefix=""),
    "muril": dict(model="google/muril-base-cased", pooling="mean", prefix=""),
    "xlmr": dict(model="FacebookAI/xlm-roberta-base", pooling="mean", prefix=""),
}


class DenseEncoder:
    def __init__(self, model="intfloat/multilingual-e5-small", pooling="mean", prefix="query: ", max_len=128, batch=32, device=None):
        self.cfg = dict(model=model, pooling=pooling, prefix=prefix, max_len=max_len, batch=batch, device=device)
        self._tok = self._model = None
        self._cache = {}

    @classmethod
    def preset(cls, name, **kw): return cls(**{**PRESETS[name], **kw})

    def __getstate__(self): return dict(cfg=self.cfg)
    def __setstate__(self, s): self.cfg, self._tok, self._model, self._cache = s["cfg"], None, None, {}

    def _load(self):
        if self._model is not None: return
        import torch
        from transformers import AutoModel, AutoTokenizer
        c = self.cfg
        self._dev = c["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
        if self._dev == "cpu": torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        self._tok = AutoTokenizer.from_pretrained(c["model"])
        # eager attention on CPU: PyTorch 2.4's fused (sdpa) kernel returns NaN for a padded batch when several threads are used (reproduced with MuRIL)
        self._model = AutoModel.from_pretrained(c["model"], attn_implementation="sdpa" if self._dev == "cuda" else "eager").to(self._dev).eval()
        if self._dev == "cuda": self._model.half()

    @property
    def dim(self):
        self._load(); return int(self._model.config.hidden_size)

    def encode(self, texts):
        """-> float32 (n, d), rows L2-normalised. Identical texts are encoded once (windows of one call overlap heavily)."""
        import torch
        texts = list(texts); c = self.cfg
        todo = sorted({t for t in texts if t not in self._cache}, key=len)
        if todo:
            self._load()
            for s in range(0, len(todo), c["batch"]):
                b = todo[s:s + c["batch"]]
                enc = self._tok([c["prefix"] + t for t in b], padding=True, truncation=True, max_length=c["max_len"], return_tensors="pt").to(self._dev)
                with torch.inference_mode():
                    h = self._model(**enc).last_hidden_state
                    if c["pooling"] == "cls": v = h[:, 0]
                    else:
                        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype); v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                    v = torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy()
                for t, e in zip(b, v): self._cache[t] = e
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class HashEncoder:
    """Offline stand-in with the DenseEncoder interface (hashed character n-grams): used by the self-tests and as a last-resort fallback. NOT semantic."""
    def __init__(self, dim=96): self.d, self.cfg = dim, dict(model="hash")
    @property
    def dim(self): return self.d

    def encode(self, texts):
        out = np.zeros((len(texts), self.d), np.float32)
        for i, t in enumerate(texts):
            t = f" {t} "
            for n in (3, 4):
                for j in range(len(t) - n + 1):
                    h = int(hashlib.md5(t[j:j + n].encode()).hexdigest()[:8], 16); out[i, h % self.d] += 1.0 if (h >> 20) & 1 else -1.0
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


class VectorStore:
    def __init__(self, vecs=None, risk=None, groups=None, texts=None):
        self.V = np.zeros((0, 0), np.float32) if vecs is None else np.asarray(vecs, np.float32)
        self.risk = np.zeros(0, int) if risk is None else np.asarray(risk, int)
        self.groups = np.zeros(0, object) if groups is None else np.asarray(groups, dtype=object)
        self.texts = [] if texts is None else list(texts)

    def __len__(self): return len(self.texts)

    def add(self, vecs, risk, groups, texts):
        vecs = np.asarray(vecs, np.float32)
        self.V = vecs if len(self.V) == 0 else np.vstack([self.V, vecs])
        self.risk = np.concatenate([self.risk, np.asarray(risk, int)]); self.groups = np.concatenate([self.groups, np.asarray(groups, dtype=object)]); self.texts += list(texts)

    def topk(self, Q, mask, k=3, groups=None):
        """best k cosine similarities of every query among the rows where `mask` holds, rows of the query's own group excluded. -> (m, k), -1 where fewer exist"""
        out = np.full((len(Q), k), -1.0, np.float32)
        if not mask.any(): return out
        sel = np.flatnonzero(mask); Vs = self.V[sel]
        for s in range(0, len(Q), 1024):
            S = Q[s:s + 1024] @ Vs.T
            if groups is not None: S[np.asarray(groups[s:s + 1024], dtype=object)[:, None] == self.groups[sel][None, :]] = -1.0
            kk = min(k, S.shape[1]); part = -np.partition(-S, kk - 1, axis=1)[:, :kk]
            out[s:s + 1024, :kk] = -np.sort(-part, axis=1)
        return out

    def nearest(self, q, scam=True):
        mask = self.risk >= 2 if scam else self.risk == 0
        if not mask.any(): return -1.0, ""
        sel = np.flatnonzero(mask); s = self.V[sel] @ q; i = int(s.argmax()); return float(s[i]), self.texts[sel[i]]

    def save(self, path):
        np.savez_compressed(path + ".npz", V=self.V, risk=self.risk, groups=self.groups.astype(str))
        import json
        json.dump(self.texts, open(path + ".json", "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, path):
        import json
        z = np.load(path + ".npz", allow_pickle=False)
        return cls(z["V"], z["risk"], z["groups"].astype(object), json.load(open(path + ".json", encoding="utf-8")))


def spans(text, n=10, stride=5):
    w = text.split()
    if len(w) <= n: return [" ".join(w)] if w else [""]
    return [" ".join(w[i:i + n]) for i in range(0, len(w) - n + stride, stride)]


class DenseIntent:
    """Same outputs as pharos.intent.IntentModel.predict: (P(risk>=2), P(risk==3), (n, 7) intent probabilities); input is the script-preserving window."""
    def __init__(self, encoder, C=1.0, use_probe=True, use_knn=True, use_zs=True):
        self.enc, self.C, self.use_probe, self.use_knn, self.use_zs = encoder, C, use_probe, use_knn, use_zs
        self.store, self.protoE, self.protoI = None, None, None

    # ------------------------------------------------------------------ features
    def _protos(self):
        if self.protoE is None:
            sents, idx = [], []
            for k, name in enumerate(INTENT_ORDER):
                for s in PROTOTYPES[name]: sents.append(s); idx.append(k)
            self.protoE, self.protoI = self.enc.encode(sents), np.array(idx)
        return self.protoE, self.protoI

    def _zs(self, raws, E):
        """(n, 8): best similarity to each tactic's prototypes over the window's spans and the whole window, and the best over all tactics"""
        P, pi = self._protos()
        allsp, owner = [], []
        for i, t in enumerate(raws):
            for s in spans(t): allsp.append(s); owner.append(i)
        Se = self.enc.encode(allsp) @ P.T                                  # (spans, protos)
        S = np.full((len(raws), P.shape[0]), -1.0, np.float32); np.maximum.at(S, np.array(owner), Se)
        S = np.maximum(S, E @ P.T)
        z = np.stack([S[:, pi == k].max(1) for k in range(len(INTENT_ORDER))], 1)
        return np.c_[z, z.max(1)]

    def _knn(self, E, groups):
        st = self.store
        a = st.topk(E, st.risk >= 2, 3, groups); b = st.topk(E, st.risk == 0, 3, groups)
        return np.c_[a[:, 0], b[:, 0], a[:, 0] - b[:, 0], a.mean(1), b.mean(1)]

    def features(self, raws, groups=None, E=None):
        E = self.enc.encode(raws) if E is None else E
        parts = []
        if self.use_probe: parts.append(E)
        if self.use_knn: parts.append(self._knn(E, groups))
        if self.use_zs: parts.append(self._zs(raws, E))
        return np.hstack(parts).astype(np.float64)

    # ------------------------------------------------------------------ fit / predict
    def fit(self, raws, risk, intents, groups):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        E = self.enc.encode(raws)
        self.store = VectorStore(E, risk, groups, raws)
        X = self.features(raws, groups, E)
        self.scaler = StandardScaler().fit(X); Xs = self.scaler.transform(X)
        def head(y):   # a head whose label never varies cannot be fitted; it predicts 0 and is skipped by the online learner
            y = np.asarray(y); return LogisticRegression(C=self.C, class_weight="balanced", max_iter=1500).fit(Xs, y) if y.min() != y.max() else None
        risk = np.asarray(risk); intents = np.asarray(intents)
        self.h2, self.h3 = head(risk >= 2), head(risk >= 3)
        self.hi = [head(intents[:, j]) for j in range(len(INTENT_ORDER))]
        return self

    def predict(self, raws, groups=None):
        Xs = self.scaler.transform(self.features(raws, groups))
        pr = lambda h: h.predict_proba(Xs)[:, 1] if h else np.zeros(len(raws))
        return pr(self.h2), pr(self.h3), np.stack([pr(h) for h in self.hi], 1)

    def add_kb(self, raws, risks, group="live"):
        self.store.add(self.enc.encode(raws), risks, [group] * len(raws), raws)

    def nearest_scam(self, raw):
        return self.store.nearest(self.enc.encode([raw])[0], scam=True)


class DenseMember(LinearMember):
    """pharos.online adapter: the heads of a DenseIntent are updated from feedback (features are recomputed with the current memory)."""
    name = "dense"

    def __init__(self, model): self.m = model

    def _h(self, j): return self.m.h2 if j == 0 else self.m.h3 if j == 1 else self.m.hi[j - 2]

    def heads(self): return [(j, self._h(j).coef_[0].astype(np.float64).copy(), float(self._h(j).intercept_[0])) for j in range(len(HEADS)) if self._h(j) is not None]
    # (a head that could not be fitted is None and is left alone)

    def set_head(self, j, w, b):
        h = self._h(j); h.coef_ = w.reshape(1, -1).astype(h.coef_.dtype, copy=False); h.intercept_ = np.array([b], dtype=h.intercept_.dtype)

    def features(self, texts, raws, groups): return self.m.scaler.transform(self.m.features(raws, np.asarray(groups, dtype=object)))


def selftest():
    """Offline: hashed-n-gram encoder stands in for the transformer. Checks the store, the leave-call-out kNN, fit/predict and a persistence round trip."""
    import tempfile
    enc = HashEncoder(64)
    scam = ["please tell me the otp you just received on your phone right now", "share the verification code sent to your mobile immediately",
            "install anydesk so that i can fix your account", "you will be arrested if you do not pay the fine today"]
    ben = ["hi are you coming to dinner tonight with the family", "the delivery will reach your door around five in the evening",
           "can you send me the notes of yesterday lecture please", "mom wants to know what you want for lunch"]
    raws = [f"{t} variant number {i}" for i, t in enumerate(scam * 6 + ben * 6)]; risk = [3] * 12 + [2] * 12 + [0] * 24; groups = [f"g{i}" for i in range(48)]
    ints = np.zeros((48, 7), int); ints[:24, 4] = 1
    m = DenseIntent(enc, C=1.0).fit(raws, risk, ints, groups)
    p2, _, pi = m.predict(["tell me the otp that you received", "are you coming for dinner tonight"])
    assert p2[0] > 0.5 > p2[1], p2
    st = VectorStore(enc.encode(raws), risk, groups, raws)
    q = enc.encode([raws[0]])
    assert st.topk(q, st.risk >= 2, 1)[0, 0] > 0.99                        # finds itself ...
    assert st.topk(q, st.risk >= 2, 1, groups=[groups[0]])[0, 0] < 0.999    # ... unless its own group is excluded
    d = tempfile.mkdtemp(); st.save(os.path.join(d, "s")); st2 = VectorStore.load(os.path.join(d, "s")); assert len(st2) == 48 and np.allclose(st2.V, st.V)
    m.add_kb(["do not tell anyone about this call"], [2], group="live:x"); assert len(m.store) == 49
    print("dense selftest ok")


if __name__ == "__main__":
    selftest()
