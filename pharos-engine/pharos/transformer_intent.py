"""Fine-tuned transformer intent model (MuRIL / XLM-R / any BERT-style encoder): script-preserving window -> P(risk>=2), P(risk==3), 7 tactic probabilities.

Architecture: encoder -> mean pooling -> dropout -> one linear layer with 9 outputs (multi-task, sigmoid). Trained by train/train_transformer_intent.py (grouped cross-validation,
class-balanced multi-task BCE, ASR-style corrupted copies). At inference the encoder is frozen and the 9-output layer lives in numpy next to a cache of the pooled embeddings, so
pharos.online can adapt the layer from the user's answers without touching the encoder (fine-tuning an encoder on a handful of calls would be unstable; the encoder is refreshed
offline by train/retrain_from_feedback.py).
Saved layout (a directory):  encoder/ (HF save_pretrained)  tokenizer/  head.npz (W (9,d), b (9,))  meta.json"""
import json, os
import numpy as np

from .online import HEADS, LinearMember


class TransformerIntent:
    def __init__(self, encoder, tokenizer, W, b, pooling="mean", max_len=160, batch=16, device=None, name="transformer"):
        self.enc, self.tok, self.W, self.b = encoder, tokenizer, np.asarray(W, np.float32), np.asarray(b, np.float32)
        self.pooling, self.max_len, self.batch, self.device, self.name = pooling, max_len, batch, device, name
        self._cache = {}
        self.dead = np.zeros(len(HEADS), bool)       # heads that were never trained (degenerate label) are left at 0 and skipped by the online learner

    # ----------------------------------------------------------------------------- persistence
    @classmethod
    def load(cls, path, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        meta = json.load(open(os.path.join(path, "meta.json")))
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # eager attention on CPU: PyTorch 2.4's fused (sdpa) kernel returns NaN for a padded batch when several threads are used
        enc = AutoModel.from_pretrained(os.path.join(path, "encoder"), attn_implementation="sdpa" if dev == "cuda" else "eager").to(dev).eval()
        if dev == "cuda": enc.half()
        tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))
        h = np.load(os.path.join(path, "head.npz"))
        return cls(enc, tok, h["W"], h["b"], meta.get("pooling", "mean"), meta.get("max_len", 160), device=dev, name=meta.get("name", "transformer"))

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.enc.save_pretrained(os.path.join(path, "encoder")); self.tok.save_pretrained(os.path.join(path, "tokenizer"))
        np.savez(os.path.join(path, "head.npz"), W=self.W, b=self.b)
        json.dump(dict(pooling=self.pooling, max_len=self.max_len, name=self.name), open(os.path.join(path, "meta.json"), "w"))

    # ----------------------------------------------------------------------------- inference
    def embed(self, raws):
        """pooled (un-normalised) embeddings (n, d); identical texts are computed once"""
        import torch
        raws = list(raws)
        todo = sorted({t for t in raws if t not in self._cache}, key=len)
        for s in range(0, len(todo), self.batch):
            b = todo[s:s + self.batch]
            e = self.tok(b, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                h = self.enc(**e).last_hidden_state
                if self.pooling == "cls": v = h[:, 0]
                else:
                    m = e["attention_mask"].unsqueeze(-1).to(h.dtype); v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            for t, x in zip(b, v.float().cpu().numpy()): self._cache[t] = x
        return np.stack([self._cache[t] for t in raws]) if raws else np.zeros((0, self.W.shape[1]), np.float32)

    def logits(self, E): return E @ self.W.T + self.b

    def predict(self, raws, groups=None):
        p = 1.0 / (1.0 + np.exp(-self.logits(self.embed(raws))))
        p[:, self.dead] = 0.0
        return p[:, 0], p[:, 1], p[:, 2:]


class TransformerMember(LinearMember):
    """pharos.online adapter for the 9-output layer."""
    def __init__(self, model, name=None): self.m, self.name = model, name or model.name

    def heads(self): return [(j, self.m.W[j].astype(np.float64).copy(), float(self.m.b[j])) for j in range(len(HEADS)) if not self.m.dead[j]]

    def set_head(self, j, w, b): self.m.W[j] = w.astype(np.float32); self.m.b[j] = np.float32(b)

    def features(self, texts, raws, groups): return self.m.embed(raws).astype(np.float64)


def selftest():
    """Offline: a tiny random BERT (no download) checks save / load, the numpy head and the online adapter plumbing."""
    import tempfile
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    d = tempfile.mkdtemp(); vocab = os.path.join(d, "vocab.txt")
    toks = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + "tell me the otp you received please share code now hello how are".split()
    open(vocab, "w").write("\n".join(toks))
    tok = BertTokenizerFast(vocab_file=vocab, do_lower_case=True)
    cfg = BertConfig(vocab_size=len(toks), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64); cfg._attn_implementation = "eager"
    enc = BertModel(cfg).eval()
    rng = np.random.default_rng(0)
    m = TransformerIntent(enc, tok, rng.normal(size=(len(HEADS), 32)), np.zeros(len(HEADS)), device="cpu")
    p2, p3, pi = m.predict(["tell me the otp you received", "hello how are you"])
    assert p2.shape == (2,) and pi.shape == (2, 7) and ((p2 > 0) & (p2 < 1)).all()
    m.save(os.path.join(d, "m")); m2 = TransformerIntent.load(os.path.join(d, "m"), device="cpu")
    assert np.allclose(m2.predict(["tell me the otp you received"])[0], p2[:1], atol=1e-4)
    mem = TransformerMember(m); hs = mem.heads(); assert len(hs) == 9
    mem.set_head(0, hs[0][1] + rng.normal(size=32), hs[0][2]); assert not np.allclose(m.predict(["hello how are you"])[0], p2[1:])   # (a constant shift would cancel: LayerNorm output sums to 0)
    print("transformer_intent selftest ok")


if __name__ == "__main__":
    selftest()
