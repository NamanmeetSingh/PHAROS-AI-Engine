"""Entity tagging for the evidence of an alert: who the caller claims to be (ORG), which document or credential is asked for (DOC, CRED), which app the victim is told to
install (TOOL) and the money involved (AMOUNT). Structured model: a linear-chain CRF over tokens, with a fuzzy gazetteer as one feature source.

Why both. The gazetteer knows names it has seen and tolerates ASR damage ("any desk", "enydesk" -> AnyDesk: edit distance on the Roman-normalised form); the CRF learns the
context in which a name occurs ("install ___ app", "calling from ___ bank") and so tags a tool or an organisation that is in no list. Features are computed on the
Roman-normalised token (pharos.text.normalize) as well as the surface form, so a Hindi, a Punjabi and an English mention share evidence.

Supervision: the gold annotations of the authored dialogue corpus (data-v2: 282 entities in 5 types, all five language forms). They are not exhaustive (the author marked the
telling entities, not every bank name), so measured precision is a lower bound.
Without `sklearn-crfsuite` the tagger falls back to the gazetteer alone."""
import re
import numpy as np

from .text import normalize

TYPES = ["ORG", "AMOUNT", "DOC", "CRED", "TOOL"]
_TOK = re.compile(r"[^\s,;:!?()\"“”‘’।॥]+")
_NUM = set("zero one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand lakh lakhs crore "
           "hazaar hazar lac ek do teen char paanch panch chhe saat aath nau das bees tees chalis pachas saath sattar assi nabbe sau sattar".split())
_CUR = re.compile(r"^(?:rupees?|rupaye|rupay|rs\.?|inr|paise|paisa|rupiya|rupe)$")

SEED = {   # a small seed so the shipped tagger knows the common names before any call has taught it
    "TOOL": ["anydesk", "quicksupport", "teamviewer", "ammyy", "rustdesk", "telegram", "zoom", "skype", "microsoft teams", "yono", "google meet"],
    "ORG": ["sbi", "hdfc bank", "icici bank", "axis bank", "pnb", "kotak", "rbi", "sebi", "cbi", "ed", "ncb", "trai", "airtel", "jio", "vodafone", "amazon", "flipkart", "paytm",
            "fedex", "dhl", "blue dart", "india post", "income tax department", "customs", "cyber crime", "police", "enforcement directorate"],
    "DOC": ["aadhaar", "pan", "kyc", "passport", "gst", "e-challan", "driving licence"],
    "CRED": ["otp", "cvv", "pin", "upi pin", "verification code", "card number"],
}


def tokenize(text):
    return [(m.group().rstrip("."), m.start(), m.start() + len(m.group().rstrip("."))) for m in _TOK.finditer(text) if m.group().rstrip(".")]


def bio_labels(text, entities):
    """token-level BIO labels from character-located gold entities (case-insensitive first match not yet used)"""
    toks = tokenize(text); lab = ["O"] * len(toks); low = text.lower(); used = []
    for e in sorted(entities, key=lambda e: -len(e["text"])):
        s = low.find(e["text"].lower())
        while s >= 0 and any(a <= s < b for a, b in used): s = low.find(e["text"].lower(), s + 1)
        if s < 0: continue
        used.append((s, s + len(e["text"])))
        first = True
        for i, (_, a, b) in enumerate(toks):
            if a < s + len(e["text"]) and b > s:
                lab[i] = ("B-" if first else "I-") + e["type"]; first = False
    return toks, lab


def edit_distance(a, b, limit=2):
    if abs(len(a) - len(b)) > limit: return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1): cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > limit: return limit + 1
        prev = cur
    return prev[-1]


class Gazetteer:
    """normalised name -> type, with edit-distance tolerance for longer names (ASR damage)"""
    def __init__(self, entries=None):
        self.d = {}
        for typ, names in (entries or SEED).items():
            for n in names: self.add(n, typ)

    def add(self, name, typ):
        k = " ".join(normalize(name).split())
        if k: self.d.setdefault(k, typ)
        self._by_len = None

    def lookup(self, key):
        """-> (type, exact?) or (None, False)"""
        if key in self.d: return self.d[key], True
        if len(key) < 6: return None, False
        if self._by_len is None:
            self._by_len = {}
            for k, t in self.d.items(): self._by_len.setdefault(len(k), []).append((k, t))
        lim = 1 if len(key) < 10 else 2
        for L in range(len(key) - lim, len(key) + lim + 1):
            for k, t in self._by_len.get(L, ()):
                if len(k) >= 6 and edit_distance(key, k, lim) <= lim: return t, False
        return None, False

    def tag_tokens(self, toks):
        """per-token gazetteer feature: (type, B/I, exact) from the longest match of 1-3 tokens starting at each position"""
        n = [normalize(t) or t.lower() for t, _, _ in toks]; out = [("O", "", False)] * len(toks)
        for i in range(len(toks)):
            for L in (3, 2, 1):
                if i + L > len(toks): continue
                typ, exact = self.lookup(" ".join(n[i:i + L]))
                if typ:
                    for j in range(i, i + L):
                        if out[j][0] == "O" or L > 1: out[j] = (typ, "B" if j == i else "I", exact)
                    break
        return out


def _shape(w):
    s = re.sub(r"[A-Z]", "A", w); s = re.sub(r"[a-z]", "a", s); s = re.sub(r"\d", "0", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def token_features(toks, gaz_tags, i):
    w = toks[i][0]; lw = w.lower(); nw = normalize(w) or lw
    f = {"bias": 1.0, "w": lw, "n": nw, "n3": nw[-3:], "n2": nw[-2:], "p3": nw[:3], "shape": _shape(w), "digit": w.isdigit(), "len": min(len(w), 12),
         "num": nw in _NUM or w.isdigit(), "cur": bool(_CUR.match(nw)), "gaz": gaz_tags[i][0], "gazx": gaz_tags[i][0] + str(gaz_tags[i][2]), "gazbi": gaz_tags[i][0] + gaz_tags[i][1]}
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(toks):
            nj = normalize(toks[j][0]) or toks[j][0].lower()
            f.update({f"{d}:n": nj, f"{d}:gaz": gaz_tags[j][0], f"{d}:num": nj in _NUM or toks[j][0].isdigit(), f"{d}:cur": bool(_CUR.match(nj))})
        else: f[f"{d}:pad"] = True
    return f


class EntityTagger:
    def __init__(self, gazetteer=None, crf=None, use_gaz_feats=True):
        self.gaz, self.crf, self.use_gaz = gazetteer or Gazetteer(), crf, use_gaz_feats

    def _feats(self, toks, gaz=None):
        g = (gaz or self.gaz).tag_tokens(toks) if self.use_gaz else [("O", "", False)] * len(toks)
        return [token_features(toks, g, i) for i in range(len(toks))]

    @classmethod
    def fit(cls, texts, entities, groups=None, c1=0.1, c2=0.1, max_iter=150, use_crf=True, seed_gaz=True, use_gaz_feats=True, folds=5):
        """groups: one id per text (e.g. the scam-story family). The CRF is trained on gazetteer features that were cross-fitted: a text sees a list built from the
        OTHER groups only, as the test-time list will not contain that text's own entity either. Without this the CRF learns to trust the list blindly (the names in the
        training text are always in the list) and its recall on names the list lacks collapses."""
        names = lambda ents: [e for e in ents if e["type"] != "AMOUNT"]       # amounts are number patterns, not names to look up
        def build(skip_texts=()):
            g = Gazetteer(SEED if seed_gaz else {})
            for i, ents in enumerate(entities):
                if i in skip_texts: continue
                for e in names(ents): g.add(e["text"], e["type"])
            return g
        gaz = build()
        tg = cls(gaz, use_gaz_feats=use_gaz_feats)
        if use_crf:
            import sklearn_crfsuite
            ug = sorted(set(groups)) if groups is not None else []
            bucket = {g: i % folds for i, g in enumerate(ug)}
            cross = {b: build({i for i, g in enumerate(groups) if bucket[g] == b}) for b in range(folds)} if groups is not None and use_gaz_feats else None
            X, y = [], []
            for i, (t, ents) in enumerate(zip(texts, entities)):
                toks, lab = bio_labels(t, ents)
                if not toks: continue
                X.append(tg._feats(toks, cross[bucket[groups[i]]] if cross else None)); y.append(lab)
            tg.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iter, all_possible_transitions=True).fit(X, y)
        return tg

    def tag(self, text):
        """-> [dict(text, type, start, end)]"""
        toks = tokenize(text)
        if not toks: return []
        if self.crf is not None: lab = self.crf.predict_single(self._feats(toks))
        else:   # gazetteer only
            g = self.gaz.tag_tokens(toks); lab = [("O" if t == "O" else f"{bi}-{t}") for t, bi, _ in g]
        out, cur = [], None
        for (w, a, b), l in zip(toks, lab):
            if l.startswith("B-") or (l.startswith("I-") and (cur is None or cur["type"] != l[2:])):
                cur = dict(type=l[2:], start=a, end=b); out.append(cur)
            elif l.startswith("I-") and cur is not None: cur["end"] = b
            else: cur = None
        for e in out: e["text"] = text[e["start"]:e["end"]]
        return out


def prf(gold, pred):
    """entity-level counts: exact span + type match. gold, pred: lists (per text) of (start, end, type)"""
    tp = fp = fn = 0
    for g, p in zip(gold, pred):
        g, p = set(g), set(p); tp += len(g & p); fp += len(p - g); fn += len(g - p)
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    return dict(tp=tp, fp=fp, fn=fn, P=P, R=R, F1=2 * P * R / max(1e-9, P + R))


def selftest():
    g = Gazetteer()
    assert g.lookup("anydesk")[0] == "TOOL" and g.lookup("enydesk")[0] == "TOOL" and g.lookup("nothingatall")[0] is None
    texts = ["please install anydesk app now", "i am calling from hdfc bank customer care", "tell me the otp on your phone", "pay five thousand rupees today"]
    ents = [[dict(text="anydesk", type="TOOL")], [dict(text="hdfc bank", type="ORG")], [dict(text="otp", type="CRED")], [dict(text="five thousand rupees", type="AMOUNT")]]
    toks, lab = bio_labels(texts[3], ents[3]); assert lab == ["O", "B-AMOUNT", "I-AMOUNT", "I-AMOUNT", "O"], lab
    t = EntityTagger.fit(texts * 6, ents * 6, use_crf=False)
    assert any(e["type"] == "TOOL" for e in t.tag("download any desk and share the code"))
    try:
        import sklearn_crfsuite  # noqa: F401
        t2 = EntityTagger.fit(texts * 6, ents * 6)
        r = t2.tag("kindly install quicksupport application")
        assert t2.crf is not None and isinstance(r, list)
    except ImportError: pass
    print("entities selftest ok")


if __name__ == "__main__":
    selftest()
