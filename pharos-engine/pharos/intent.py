"""Phase 2b intent classifier: rolling transcript window -> P(risk>=2), P(risk==3), P(each intent).

Input is the last few seconds of conversation as the ASR gives it, in one of two views:
  split channels (the app's VOICE_DOWNLINK / VOICE_UPLINK): remote words as-is, local words prefixed 'L_'
  mixed audio (VoIP / the role-played recordings):          all words, no speaker information
Training uses both views, so the model works without channel separation. Features: word + char n-gram TF-IDF
on the Roman-normalised text, plus the L1 keyword weights."""
import math, re
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .l1 import context, scan, AUT, FIN, ISO, URG, CRD, REM, THR
from .text import normalize

INTENTS = [AUT, FIN, ISO, URG, CRD, REM, THR]
N_REMOTE, N_LOCAL, N_MIXED = 45, 20, 60  # words of context kept


def window(turns, view):
    """turns: [(spk, text)] in call order. -> model input string."""
    toks = [(s, w) for s, t in turns for w in normalize(t).split()]
    if view == "mixed": return " ".join(w for _, w in toks[-N_MIXED:])
    r = [w for s, w in toks if s == "remote"][-N_REMOTE:]
    l = ["L_" + w for s, w in toks if s == "local"][-N_LOCAL:]
    return " ".join(r + l)


_PUNCT = re.compile(r"[\s!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~।॥“”‘’…—–]+")


def clean_raw(s):
    """Light cleaning that KEEPS the script (Devanagari / Gurmukhi / Roman): the transformer and dense members were pre-trained on native text, so they
    read the ASR output as written, not the lossy Roman transliteration the TF-IDF model uses. Digits are unified, punctuation removed, lower-cased."""
    from .text import _DIGITS
    return _PUNCT.sub(" ", s.translate(_DIGITS)).lower().strip()


def window_raw(turns, view):
    """Same window as `window` (same word budget per view) but script-preserving. turns: [(spk, raw text)]"""
    toks = [(s, w) for s, t in turns for w in clean_raw(t).split()]
    if view == "mixed": return " ".join(w for _, w in toks[-N_MIXED:])
    r = [w for s, w in toks if s == "remote"][-N_REMOTE:]
    l = ["L_" + w for s, w in toks if s == "local"][-N_LOCAL:]
    return " ".join(r + l)


def noisify(text, rng, p_drop=0.07, p_char=0.06, p_split=0.03):
    """ASR-style corruption for training/robustness tests: dropped words, mangled spellings, split words.
    (Real transcripts here show 'workshop' for WhatsApp, 'CB' for CVV, 'customer sport'.)"""
    out = []
    for w in text.split():
        r = rng.random()
        if r < p_drop: continue
        if len(w) > 3 and r < p_drop + p_char:
            i = rng.randrange(1, len(w) - 1)
            w = w[:i] + rng.choice(("", w[i], rng.choice("aeiou"), w[i + 1] + w[i] if i + 1 < len(w) else w[i])) + w[i + 1:]
        elif len(w) > 6 and r < p_drop + p_char + p_split:
            i = rng.randrange(2, len(w) - 2); out.append(w[:i]); w = w[i:]
        out.append(w)
    return " ".join(out)


def _l1(text):
    t = text.replace("L_", "")
    _, by, warn = scan(t)
    return [by.get(i, 0) / 3.0 for i in INTENTS] + [float(warn), *context(t)]


class IntentModel:
    """use_l2: add the L2 retrieval features (similarity to the nearest known scam window / benign window)."""
    def __init__(self, C=4.0, use_l2=True, use_l1=True):
        self.C, self.use_l2, self.use_l1 = C, use_l2, use_l1      # use_l1 / use_l2 exist for the ablation study

    def _l2(self, texts, groups=None, want_idx=False):
        """cosine similarity to the knowledge base of training windows; rows from the same dialogue (`groups`) are
        excluded while training, otherwise every window would simply retrieve itself."""
        Q, out, idx = self.w.transform(texts), [], []
        for s in range(0, Q.shape[0], 800):
            S = (Q[s:s + 800] @ self.kbX.T).toarray()
            if groups is not None: S[np.asarray(groups[s:s + 800])[:, None] == self.kbg[None, :]] = -1.0
            Ss, Sb = np.where(self.kbs[None, :], S, -1.0), np.where(self.kbb[None, :], S, -1.0)
            ms, mb = Ss.max(1), Sb.max(1)
            out.append(np.stack([ms, mb, ms - mb], 1)); idx.append(Ss.argmax(1))
        out = np.vstack(out)
        return (out, np.concatenate(idx)) if want_idx else out

    def _X(self, texts, fit=False, groups=None):
        if fit:  # self.w is fitted by fit() because the L2 knowledge base needs it first
            self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=120000).fit(texts)
        parts = [self.w.transform(texts), self.c.transform(texts)]
        if getattr(self, "use_l1", True): parts.append(sp.csr_matrix(np.array([_l1(t) for t in texts])))
        if self.use_l2: parts.append(sp.csr_matrix(self._l2(texts, groups)))
        if getattr(self, "use_res", False): parts.append(self.hasher.transform(texts))      # online-only block, see add_residual
        return sp.hstack(parts).tocsr()

    def fit(self, texts, risk, intents, groups=None, weights=None):
        """risk: ints 0-3; intents: (n, 7) 0/1 matrix; groups: dialogue id per row (for leave-dialogue-out L2 features)"""
        risk = np.asarray(risk)
        self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000).fit(texts)
        self.kbX, self.kbs, self.kbb = self.w.transform(texts), risk >= 2, risk == 0
        self.kbg = np.asarray(groups if groups is not None else np.arange(len(texts)))
        self.kbtext = list(texts)
        X = self._X(texts, fit=True, groups=self.kbg)
        mk = lambda: LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)
        self.h2 = mk().fit(X, np.asarray(risk) >= 2, sample_weight=weights)
        self.h3 = mk().fit(X, np.asarray(risk) >= 3, sample_weight=weights)
        self.hi = []
        for j in range(len(INTENTS)):
            y = np.asarray(intents)[:, j]
            self.hi.append(mk().fit(X, y, sample_weight=weights) if y.min() != y.max() else None)
        return self

    def add_residual(self, n_features=2 ** 16):
        """An online-only block of hashed word uni/bi-grams, appended to every head with weight 0 (the predictions do not change). The TF-IDF vocabulary is fixed when the model is
        trained, so a word that only appears in a new scam script cannot get a weight; hashed features have no vocabulary, so pharos.online can learn them from the user's answers."""
        from sklearn.feature_extraction.text import HashingVectorizer
        if getattr(self, "use_res", False): return self
        self.hasher = HashingVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2), n_features=n_features, alternate_sign=False, binary=True, norm="l2")
        self.res_n = n_features
        for h in [self.h2, self.h3] + list(self.hi):
            if h is None: continue
            h.coef_ = np.hstack([h.coef_, np.zeros((1, n_features), h.coef_.dtype)]); h.n_features_in_ = h.coef_.shape[1]
        self.use_res = True
        return self

    def nearest_scam(self, text):
        """(similarity, known scam window) most like `text`: the L2 'why' shown to the user."""
        f, idx = self._l2([text], want_idx=True)
        return float(f[0, 0]), self.kbtext[int(idx[0])]

    def key_phrase(self, text, n=6, drop=0.4):
        """Explainability: the stretch of the window the scam score leans on most. Runs of n words are cut out one at a time (stride n/2) and the run whose
        removal lowers the model's log-odds of risk>=2 most is returned (None if no run lowers it by at least `drop`). Log-odds, not probability, because a clear
        scam sits at 0.99 and no single run moves that. Model-agnostic and faithful, and it works for Hindi/Punjabi where keyword lists do not.
        (Linear-model word weights were tried first: they listed function words such as 'will' and 'to'.)"""
        w = text.split()
        if len(w) < 2 * n: return None
        starts = list(range(0, len(w) - n + 1, max(1, n // 2)))
        p = np.clip(self.predict([text] + [" ".join(w[:i] + w[i + n:]) for i in starts])[0], 1e-4, 1 - 1e-4)
        d = np.log(p[0] / (1 - p[0])) - np.log(p[1:] / (1 - p[1:]))
        i = int(d.argmax())
        return " ".join(w[starts[i]:starts[i] + n]).replace("L_", "") if d[i] >= drop else None

    def add_kb(self, texts, risks, group="live"):
        """Learn from the user's verdict: windows of a confirmed call join the retrieval knowledge base (the dotted loop on the 'RAG powered matrix' box).
        This only grows what a window is compared with; pharos.online changes the weights. `group` (one id per call) keeps a call's own windows out of
        the retrieval features of that same call's training windows, otherwise every window would retrieve itself."""
        risks = np.asarray(risks)
        self.kbX = sp.vstack([self.kbX, self.w.transform(texts)]).tocsr()
        self.kbs, self.kbb = np.append(self.kbs, risks >= 2), np.append(self.kbb, risks == 0)
        self.kbg = np.append(self.kbg, [group] * len(texts)); self.kbtext += list(texts)

    def predict(self, texts):
        X = self._X(texts)
        p2, p3 = self.h2.predict_proba(X)[:, 1], self.h3.predict_proba(X)[:, 1]
        pi = np.stack([h.predict_proba(X)[:, 1] if h else np.zeros(len(texts)) for h in self.hi], 1)
        return p2, p3, pi
