"""Fine-tune a transformer (MuRIL, XLM-R, ...) as the intent model, with the same grouped cross-validation as every other member.
    python train/train_transformer_intent.py --model google/muril-base-cased --oof cache/oof_muril.pkl --final models/muril          (GPU: about 40 min on a T4)
    python train/train_transformer_intent.py --model google/muril-base-cased --folds 5 --only-fold 0 --limit 3000 --epochs 1       (CPU smoke test)
    python train/train_transformer_intent.py --tiny --limit 400 --epochs 1                                                           (offline CI: random 2-layer BERT)

Input  : the script-preserving window (`xr`: Devanagari / Gurmukhi / Roman as the ASR wrote it), both views, clean + ASR-corrupted copies.
Targets: 9 sigmoid outputs (risk>=2, risk==3, 7 tactics), class-balanced BCE (pos_weight = neg/pos, clipped).
Output : out-of-fold window predictions in the train_intent.py --dump-oof format (consumed by train_ensemble.py) and, with --final, the model directory loaded by
         pharos.transformer_intent.TransformerIntent. A fine-tuned encoder is kept only if it earns its place in the stack (train_ensemble.py reports it)."""
import argparse, math, os, pickle, random, sys, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import data as DT
from pharos.online import HEADS
from pharos.transformer_intent import TransformerIntent


class Net(nn.Module):
    def __init__(self, enc, hidden, pooling="mean", drop=0.1):
        super().__init__()
        self.enc, self.pooling, self.drop, self.head = enc, pooling, nn.Dropout(drop), nn.Linear(hidden, len(HEADS))

    def pooled(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.pooling == "cls": return h[:, 0]
        m = mask.unsqueeze(-1).to(h.dtype); return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, ids, mask): return self.head(self.drop(self.pooled(ids, mask)))


def make(args, device="cpu"):
    from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel
    tok = AutoTokenizer.from_pretrained(args.tok or args.model)
    attn = "sdpa" if device == "cuda" else "eager"      # PyTorch 2.4's fused CPU kernel returns NaN for padded batches with several threads
    if args.tiny:
        cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128, max_position_embeddings=256)
        cfg._attn_implementation = attn; enc = BertModel(cfg)
    else: enc = AutoModel.from_pretrained(args.model, attn_implementation=attn)
    return enc, tok


def batches(texts, bs, rng, tok, max_len, device, shuffle=True):
    idx = list(range(len(texts)))
    if shuffle: rng.shuffle(idx)
    mega = [sorted(idx[i:i + bs * 40], key=lambda j: len(texts[j])) for i in range(0, len(idx), bs * 40)]    # similar lengths together: less padding
    order = [m[i:i + bs] for m in mega for i in range(0, len(m), bs)]
    if shuffle: rng.shuffle(order)
    for b in order:
        e = tok([texts[j] for j in b], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        yield b, e["input_ids"].to(device), e["attention_mask"].to(device)


def fit(rows, args, device):
    enc, tok = make(args, device)
    net = Net(enc, enc.config.hidden_size, args.pooling).to(device)
    texts = [r["xr"] for r in rows]; Y = torch.tensor(DT.labels(rows), dtype=torch.float32)
    pos = Y.sum(0).clamp(min=1); pw = ((len(rows) - pos) / pos).clamp(1.0, 8.0).to(device)
    n_ep = max(1, int(round(args.epochs)))
    steps = n_ep * math.ceil(len(rows) * args.sample_frac / args.bs)
    opt = torch.optim.AdamW([dict(params=net.enc.parameters(), lr=args.lr), dict(params=net.head.parameters(), lr=args.head_lr)], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, 0.1 * steps)) * max(0.0, (steps - s) / max(1, steps - 0.1 * steps)) if s > 0.1 * steps else s / max(1, 0.1 * steps))
    amp = device == "cuda"; scaler = torch.cuda.amp.GradScaler(enabled=amp)
    rng = random.Random(args.seed); t0 = time.time(); step = 0
    net.train()
    for ep in range(n_ep):
        sub = rng.sample(range(len(rows)), int(len(rows) * args.sample_frac))            # windows of one call overlap heavily: a random part per epoch is enough
        st = [texts[i] for i in sub]; ys = Y[sub]
        tot = 0.0; nb = 0
        for b, ids, mask in batches(st, args.bs, rng, tok, args.max_len, device):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logit = net(ids, mask)
            loss = nn.functional.binary_cross_entropy_with_logits(logit.float(), ys[b].to(device), pos_weight=pw)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss); nb += 1; step += 1
            if args.verbose and step % 50 == 0: print(f"    step {step}/{steps} loss {tot / nb:.4f} ({time.time() - t0:.0f}s)", flush=True)
        print(f"  epoch {ep + 1}/{n_ep} loss {tot / max(1, nb):.4f} ({time.time() - t0:.0f}s)", flush=True)
    net.eval()
    return net, tok


def predict(net, tok, texts, args, device, bs=64):
    out = np.zeros((len(texts), len(HEADS)), np.float32)
    with torch.inference_mode():
        for b, ids, mask in batches(texts, bs, random.Random(0), tok, args.max_len, device, shuffle=False):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                out[b] = torch.sigmoid(net(ids, mask).float()).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/muril-base-cased"); ap.add_argument("--tok", default=None)
    ap.add_argument("--pooling", default="mean", choices=["mean", "cls"])
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--only-fold", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--sample-frac", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="debug: train on at most this many windows")
    ap.add_argument("--oof"); ap.add_argument("--final"); ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--no-mirrors", action="store_true", default=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cpu": torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    D = DT.load(); byid = {d["id"]: d for d in D}
    print(f"{len(D)} dialogues, device {dev}, model {'tiny-random' if a.tiny else a.model}", flush=True)
    oof = {}
    from sklearn.metrics import roc_auc_score
    for fi, (tr, te) in enumerate(DT.folds(D, a.folds)):
        if a.only_fold is not None and fi != a.only_fold: continue
        R = DT.train_rows([D[i] for i in tr])
        if a.limit: R = random.Random(a.seed).sample(R, min(a.limit, len(R)))
        print(f"fold {fi}: train {len(R)} windows, test {len(te)} dialogues", flush=True)
        net, tok = fit(R, a, dev)
        for view, cond in DT.VIEWS:
            T = [s for i in te for s in DT.test_rows(D[i], view, cond)]
            P = predict(net, tok, [s["xr"] for s in T], a, dev)
            for s, p in zip(T, P): oof.setdefault((s["id"], f"{view}/{cond}"), []).append({**s, "p2": p[0], "p3": p[1], "pi": p[2:]})
            y = np.array([s["risk"] >= 2 for s in T]);
            if 0 < y.sum() < len(y): print(f"  [{view}/{cond}] window risk>=2 AUC {roc_auc_score(y, P[:, 0]):.3f}  P {(y[P[:, 0] >= .5]).mean():.2f}  R {(P[y, 0] >= .5).mean():.2f}  (n={len(y)})", flush=True)
        del net
    if a.oof:
        os.makedirs(os.path.dirname(os.path.abspath(a.oof)), exist_ok=True)
        pickle.dump((DT.slim(oof), DT.meta(D)), open(a.oof, "wb")); print("out-of-fold predictions ->", a.oof)
    if a.final:
        R = DT.train_rows(D)
        if a.limit: R = random.Random(a.seed).sample(R, min(a.limit, len(R)))
        print(f"final model on all {len(D)} dialogues ({len(R)} windows)", flush=True)
        net, tok = fit(R, a, dev)
        m = TransformerIntent(net.enc.cpu().eval(), tok, net.head.weight.detach().cpu().numpy(), net.head.bias.detach().cpu().numpy(), a.pooling, a.max_len, device="cpu",
                              name=os.path.basename(os.path.normpath(a.final)))
        m.save(a.final); print("saved", a.final)


if __name__ == "__main__":
    main()
