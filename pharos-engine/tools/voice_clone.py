"""Voice-clone detector: data, training and honest evaluation. Written for a Colab T4 (see colab/03_voice_clone.ipynb),
the pieces also run on CPU for small checks.

Why a new training run (the old Model 2A was never tested outside ASVspoof 2019 clean dev):
  * real calls are narrowband codec audio  -> every training utterance is also used after a random phone-codec chain
  * ASVspoof is English only               -> real Hindi/Punjabi/English speech (FLEURS) is added as bona fide, and
                                              Hindi/Punjabi/English TTS (MMS-TTS) as spoof, so Indian-language speech is not
                                              flagged just for being unfamiliar
  * ASVspoof silences give the game away   -> silence is stripped before cropping 1 s windows
Evaluation is on data the model never saw: ASVspoof 2021 LA eval (unseen attacks A07-A19 on real telephony codecs, per
codec) and held-out FLEURS speakers/texts; thresholds come from the codec-processed 2019 dev set only."""
import glob, os, random, subprocess, sys, tarfile, tempfile, time
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
try: import soundfile as sf     # reads flac fast; without it audio is decoded through ffmpeg
except ImportError: sf = None
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import telephony_channel as tc
from pharos.acoustic import LFCC, OCSoftmax, SR, SSLDetector, SSLNet, SpoofDetector, SpoofResNet, load_detector, voiced, windows

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- audio + data lists
def load_audio(path):
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:  # no soundfile, or mp3 etc.
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32).copy()
    if x.ndim > 1: x = x.mean(1)
    if sr != SR: x = resample_poly(x, SR, sr).astype(np.float32)
    return x


def find(root, name):
    g = glob.glob(os.path.join(root, "**", name), recursive=True)
    return g[0] if g else None


def asv2019(root, split, n=None, seed=0):
    """-> [(path, label 1=bona fide, attack)] from the CM protocol of ASVspoof 2019 LA (train or dev)."""
    proto = find(root, f"ASVspoof2019.LA.cm.{'train.trn' if split == 'train' else 'dev.trl'}.txt")
    if proto is None: raise FileNotFoundError(f"CM protocol for {split} not found under {root}; unzip LA.zip (ASVspoof2019_LA_cm_protocols)")
    d = glob.glob(os.path.join(root, "**", f"ASVspoof2019_LA_{split}", "flac"), recursive=True)[0]
    items = []
    for l in open(proto):
        p = l.split()
        if len(p) >= 5: items.append((os.path.join(d, p[1] + ".flac"), int(p[4] == "bonafide"), p[3]))
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


def asv2019_parquet(path, n_bona=None, n_spoof=None, seed=0):
    """The same list as asv2019(), read from a parquet split of the Hugging Face mirror Bisher/ASVspoof_2019_LA (columns audio, system_id, key; key 0 = bona fide),
    for when the official archives are not on Drive. The 'path' of an item is the FLAC bytes as a file object, which load_audio() reads like a path."""
    import io
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["audio", "system_id", "key"])
    keys = t.column("key").to_pylist()
    pick = []
    for want, n in ((0, n_bona), (1, n_spoof)):
        idx = [i for i, k in enumerate(keys) if k == want]
        random.Random(seed).shuffle(idx); pick += idx[:n] if n else idx
    random.Random(seed).shuffle(pick)
    sub = t.take(pick).to_pylist()
    return [(io.BytesIO(r["audio"]["bytes"]), int(r["key"] == 0), r["system_id"]) for r in sub]


def asv2021(eval_dir, keys_dir, n=20000, seed=0):
    """-> [(path, label, attack, codec)] from the 2021 LA eval trial metadata (subset 'eval' only)."""
    meta = find(keys_dir, "trial_metadata.txt")
    items = []
    for l in open(meta):
        p = l.split()   # speaker utt codec transmission attack key trim subset
        if len(p) >= 8 and p[7] == "eval": items.append((os.path.join(eval_dir, p[1] + ".flac"), int(p[5] == "bonafide"), p[4], p[2]))
    random.Random(seed).shuffle(items)
    return items[:n]


def fleurs(lang, split, n, cache="fleurs_cache"):
    """-> [(path, transcript)] for a FLEURS split (lang: en_us hi_in pa_in). Downloads the split's tsv + audio tarball."""
    from huggingface_hub import hf_hub_download
    tsv = hf_hub_download("google/fleurs", f"data/{lang}/{split}.tsv", repo_type="dataset", local_dir=cache)
    tgz = hf_hub_download("google/fleurs", f"data/{lang}/audio/{split}.tar.gz", repo_type="dataset", local_dir=cache)
    out = os.path.join(cache, lang, f"{split}_audio")
    if not os.path.isdir(out):
        with tarfile.open(tgz) as t: t.extractall(os.path.dirname(out))
    seen, res = set(), []
    for l in open(tsv, encoding="utf-8"):
        r = l.rstrip("\n").split("\t")
        if r[1] in seen: continue
        seen.add(r[1]); p = glob.glob(os.path.join(cache, lang, "**", r[1]), recursive=True)
        if p: res.append((p[0], r[2]))
        if len(res) >= n: break
    return res


def prep(items, max_s=6.0, min_s=1.0):
    """load + strip silence + cap length -> list of int16 arrays; short clips are dropped (returns kept indices)."""
    out, keep = [], []
    for i, it in enumerate(items):
        try: x = voiced(load_audio(it[0] if isinstance(it, tuple) else it))[: int(max_s * SR)]
        except Exception: continue
        if len(x) >= min_s * SR: out.append((np.clip(x, -1, 1) * 32767).astype(np.int16)); keep.append(i)
    return out, keep


# ---------------------------------------------------------------- phone channel
def _code(args):
    x, seed, codec = args
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a.wav"), os.path.join(t, "b.wav")
        wavfile.write(a, SR, x.astype(np.int16))
        if codec: tc.simulate(a, b, codec, rng=rng)
        else: tc.random_channel(a, b, rng)
        _, y = wavfile.read(b)
    return y


def through_phone(arrs, codec=None, procs=None, seed=0):
    """each int16 clip through a (random, unless `codec` is given) phone codec chain; ffmpeg runs in a process pool."""
    from multiprocessing import Pool
    with Pool(procs or max(2, (os.cpu_count() or 2))) as p:
        return p.map(_code, [(x, seed + i, codec) for i, x in enumerate(arrs)], chunksize=16)


# ---------------------------------------------------------------- TTS spoofs
class MMS:
    """facebook/mms-tts-<hin|pan|eng>: say(text) -> int16 clip (16 kHz) or None. Languages whose tokenizer needs uroman are unsupported."""
    def __init__(self, code, device=DEV):
        from transformers import AutoTokenizer, VitsModel
        self.tok, self.dev = AutoTokenizer.from_pretrained(f"facebook/mms-tts-{code}"), device
        if getattr(self.tok, "is_uroman", False): raise RuntimeError(f"mms-tts-{code} needs uroman")
        self.m = VitsModel.from_pretrained(f"facebook/mms-tts-{code}").to(device).eval()

    def say(self, text, strip=True):
        try:
            with torch.no_grad(): w = self.m(**self.tok(text, return_tensors="pt").to(self.dev)).waveform[0].float().cpu().numpy()
        except Exception as e:
            print("tts skip:", repr(e)[:80]); return None
        sr = self.m.config.sampling_rate
        if sr != SR: w = resample_poly(w, SR, sr).astype(np.float32)
        w = voiced(w) if strip else w
        return (np.clip(w, -1, 1) * 32767).astype(np.int16)[: 12 * SR] if len(w) >= SR // 2 else None


def mms_tts(code, texts, device=DEV):
    """-> list of int16 clips (>= 1 s) for the texts, silence stripped (spoof training/eval material)."""
    try: m = MMS(code, device)
    except RuntimeError as e: print(e, "; skipped"); return []
    out = [m.say(t) for t in texts]
    return [x for x in out if x is not None and len(x) >= SR][:]


def bark_tts(lang, texts, device=DEV):
    """suno/bark-small: a second, architecturally different generator, used ONLY for evaluation (en, hi)."""
    from transformers import AutoProcessor, BarkModel
    proc, m = AutoProcessor.from_pretrained("suno/bark-small"), BarkModel.from_pretrained("suno/bark-small").to(device)
    preset = {"en": "v2/en_speaker_6", "hi": "v2/hi_speaker_2"}[lang]
    out = []
    for t in texts:
        try:
            with torch.no_grad(): w = m.generate(**proc(t, voice_preset=preset).to(device)).cpu().numpy().squeeze()
            w = voiced(resample_poly(w, SR, 24000).astype(np.float32))
            if len(w) >= SR: out.append((np.clip(w, -1, 1) * 32767).astype(np.int16)[: 6 * SR])
        except Exception as e: print("bark skip:", repr(e)[:80])
    return out


# ---------------------------------------------------------------- metrics
def eer(bona, spoof):
    """EER and the threshold (score = cosine to the human centre, higher = more human)."""
    y = np.r_[np.ones(len(bona)), np.zeros(len(spoof))]; s = np.r_[bona, spoof]
    fpr, tpr, thr = roc_curve(y, s); fnr = 1 - tpr; i = np.nanargmin(np.abs(fnr - fpr))
    return float((fnr[i] + fpr[i]) / 2 * 100), float(thr[i])


def score_all(det, arrs):
    out = []
    for a in arrs:
        r = det.score(a.astype(np.float32) / 32767)
        out.append(np.nan if r is None else r[0])
    return np.array(out)


# ---------------------------------------------------------------- training
def train(bona, spoof, dev_bona, dev_spoof, out, epochs=12, steps=300, bs=96, lr=1e-4, init=None, seed=0):
    """bona/spoof: lists of int16 clips (each also present after a phone codec; pass both). dev_*: same for validation.
    Samples class-balanced random 1 s crops. Saves the best (lowest codec-dev EER) checkpoint with logistic calibration."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    ok = lambda L: [a for a in L if a is not None and len(a) >= SR and np.isfinite(a.astype(np.float32)).all()]
    bona, spoof, dev_bona, dev_spoof = ok(bona), ok(spoof), ok(dev_bona), ok(dev_spoof)
    fe, model, loss = LFCC().to(DEV), SpoofResNet().to(DEV), OCSoftmax().to(DEV)
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"]); loss.load_state_dict(ck["loss_state_dict"])
    opt = torch.optim.AdamW(list(model.parameters()) + list(loss.parameters()), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crop = lambda a: a[(s := rng.integers(0, len(a) - SR + 1)): s + SR]
    best = 1e9
    for ep in range(1, epochs + 1):
        model.train(); loss.train(); t0, tot = time.time(), 0.0
        for _ in range(steps):
            y = rng.integers(0, 2, bs)
            x = np.stack([crop((bona if t else spoof)[rng.integers(0, len(bona if t else spoof))]) for t in y]).astype(np.float32) / 32767
            x *= 10 ** (rng.uniform(-6, 6, (bs, 1)) / 20)                                     # random gain
            xb, yb = torch.from_numpy(x).unsqueeze(1).to(DEV), torch.from_numpy(y).to(DEV)
            opt.zero_grad()
            l, _ = loss(model(fe(xb)), yb)       # full fp32: with fp16 autocast the loss went NaN on the T4 (found by the Colab run)
            if not torch.isfinite(l): continue
            l.backward(); torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(loss.parameters()), 1.0)
            opt.step(); tot += l.item()
        sched.step()
        model.eval(); loss.eval()
        tmp = out + ".tmp"; torch.save({"model_state_dict": model.state_dict(), "loss_state_dict": loss.state_dict(), "config": {"arch": "resnet34", "embed_dim": 128}}, tmp)
        det = SpoofDetector(tmp, DEV)
        sb, ss = score_all(det, dev_bona), score_all(det, dev_spoof)
        e, thr = eer(sb[~np.isnan(sb)], ss[~np.isnan(ss)])
        print(f"epoch {ep:02d} loss {tot / steps:.4f} dev EER {e:.2f}% (threshold {thr:.3f}) {time.time() - t0:.0f}s", flush=True)
        if e < best:
            best = e; os.replace(tmp, out)
    # calibration: p_spoof = sigmoid(10 * (threshold - cos)), anchored at the dev EER threshold (a logistic fit on a tiny, imbalanced dev set
    # put its 0.5 point beyond cos = 1, which made everything read as ~0.6 spoof on real calls)
    det = SpoofDetector(out, DEV)
    sb, ss = score_all(det, dev_bona), score_all(det, dev_spoof)
    thr = eer(sb[~np.isnan(sb)], ss[~np.isnan(ss)])[1]
    ck = torch.load(out, map_location="cpu", weights_only=False)
    ck.update(calib=(-10.0, 10.0 * float(thr)), dev_eer=best, threshold=float(thr)); torch.save(ck, out)
    print("saved", out, "dev EER", round(best, 2), "threshold", round(float(thr), 3))
    return out


# ---------------------------------------------------------------- XLS-R fine-tuning
@torch.no_grad()
def _score_ssl(net, arrs):
    net.eval(); out = []
    for a in arrs:
        w = windows(voiced(a.astype(np.float32) / 32767), 2 * SR, SR, 8)
        out.append(np.nan if len(w) == 0 else float(net(torch.from_numpy(w).to(DEV)).float().mean()))
    net.train(); return np.array(out)


def train_ssl(bona, spoof, dev_bona, dev_spoof, out, steps=4000, bs=16, win_s=2.0, lr_ssl=2e-5, lr_head=1e-3, eval_every=500,
              source="facebook/wav2vec2-xls-r-300m", seed=0, arch="mlp"):
    """Fine-tune XLS-R 300M (CNN feature encoder frozen) as a bona fide/spoof classifier on 2 s crops of phone-codec audio.
    fp32 + gradient clipping (fp16 produced NaN losses for the CNN detector). Saves the best dev-EER checkpoint in fp16 (~600 MB)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    ok = lambda L: [a for a in L if a is not None and len(a) >= SR and np.isfinite(a.astype(np.float32)).all()]
    bona, spoof, dev_bona, dev_spoof = ok(bona), ok(spoof), ok(dev_bona), ok(dev_spoof)
    W = int(win_s * SR)
    def crop(a):
        if len(a) < W: a = np.tile(a, W // len(a) + 1)
        i = rng.integers(0, len(a) - W + 1); return a[i:i + W]
    if arch == "gat":                                    # XLS-R + graph-attention back-end (pharos/ssl_gat.py, notebook 08)
        from pharos.ssl_gat import SSLGraphNet
        net = SSLGraphNet(source).to(DEV)
    else: net = SSLNet(source).to(DEV)
    net.ssl.freeze_feature_encoder(); net.train()
    opt = torch.optim.AdamW([{"params": [q for q in net.ssl.parameters() if q.requires_grad], "lr": lr_ssl},
                             {"params": [net.layer_w, *net.head.parameters()], "lr": lr_head}], weight_decay=1e-4)
    warm = max(1, min(200, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, t / steps))))
    y = torch.tensor([1.0] * (bs // 2) + [0.0] * (bs - bs // 2)).to(DEV)
    best, run, t0 = 1e9, [], time.time()
    for step in range(1, steps + 1):
        x = np.stack([crop(bona[rng.integers(len(bona))]) for _ in range(bs // 2)] + [crop(spoof[rng.integers(len(spoof))]) for _ in range(bs - bs // 2)]).astype(np.float32) / 32767
        x *= 10 ** (rng.uniform(-6, 6, (bs, 1)) / 20)                                              # random gain
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(x).to(DEV)), y)
        if not torch.isfinite(loss): opt.zero_grad(); continue
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); run.append(loss.item())
        if step % eval_every == 0 or step == steps:
            sb, ss = _score_ssl(net, dev_bona), _score_ssl(net, dev_spoof)
            e, thr = eer(sb[~np.isnan(sb)], ss[~np.isnan(ss)])
            print(f"step {step:5d} loss {np.mean(run[-eval_every:]):.4f} dev EER {e:.2f}% (threshold {thr:.2f}) {time.time() - t0:.0f}s", flush=True)
            if e < best:
                best = e
                torch.save({"kind": "xlsr-gat" if arch == "gat" else "xlsr", "source": source if isinstance(source, str) else "custom", "threshold": float(thr), "dev_eer": float(e), "steps": step,
                            "state_dict": {k: v.half() for k, v in net.state_dict().items()}}, out)
    print("saved", out, "best dev EER", round(best, 2))
    return out


# ---------------------------------------------------------------- evaluation sets + report
def build_eval_sets(asv19_root, eval21_dir, keys_dir, n19=2000, n21=20000, n_lang=100, n_bark=60, procs=None):
    """Everything the detector is judged on, none of it used for training:
    asv19dev (+codec), asv21 (real telephony codecs, per codec), FLEURS *test* bona fide en/hi/pa (+codec),
    MMS-TTS spoof of FLEURS *test* sentences (unseen text), Bark spoof (a different generator, en/hi)."""
    E = {}
    it = asv2019(asv19_root, "dev", n19); a, k = prep(it); lab = np.array([it[i][1] for i in k])
    E["asv19dev"] = (a, lab); E["asv19dev_coded"] = (through_phone(a, procs=procs), lab)
    it = asv2021(eval21_dir, keys_dir, n21); a, k = prep(it)
    E["asv21"] = (a, np.array([it[i][1] for i in k]), [it[i][3] for i in k])
    for lang, code in (("en_us", "eng"), ("hi_in", "hin"), ("pa_in", "pan")):
        f = fleurs(lang, "test", n_lang); a, _ = prep(f)
        E[f"bona_{lang}"], E[f"bona_{lang}_coded"] = a, through_phone(a, procs=procs)
        sp = mms_tts(code, [t for _, t in f]); E[f"mms_{lang}"], E[f"mms_{lang}_coded"] = sp, through_phone(sp, procs=procs) if sp else []
    for lang, key in (("en", "en_us"), ("hi", "hi_in")):
        sp = bark_tts(lang, [t for _, t in fleurs(key, "test", n_bark)]); E[f"bark_{lang}"], E[f"bark_{lang}_coded"] = sp, through_phone(sp, procs=procs) if sp else []
    return E


def report(ckpt, E, device=DEV):
    """Table for one checkpoint. Threshold = EER point of the codec-processed 2019 dev set; 'human flagged' = bona fide scored below it
    (false alarms on real speech), 'fake caught' = spoof scored below it."""
    det = ckpt if hasattr(ckpt, "score") else load_detector(ckpt, device); R = {}
    sc = lambda arrs: score_all(det, arrs) if len(arrs) else np.array([])
    for tag in ("asv19dev", "asv19dev_coded"):
        s, lab = sc(E[tag][0]), E[tag][1]; ok = ~np.isnan(s)
        R[f"{tag} EER%"], thr = eer(s[ok & (lab == 1)], s[ok & (lab == 0)])
        if tag == "asv19dev_coded": R["threshold"] = thr
    s, lab, codec = sc(E["asv21"][0]), E["asv21"][1], np.array(E["asv21"][2]); ok = ~np.isnan(s)
    R["asv21 EER% (all)"] = eer(s[ok & (lab == 1)], s[ok & (lab == 0)])[0]
    for c in sorted(set(codec)):
        m = ok & (codec == c)
        if (lab[m] == 1).sum() > 20 and (lab[m] == 0).sum() > 20: R[f"asv21 EER% {c}"] = eer(s[m & (lab == 1)], s[m & (lab == 0)])[0]
    thr = R["threshold"]
    for k in [k for k in E if k.startswith(("bona_", "mms_", "bark_"))]:
        s = sc(E[k]); s = s[~np.isnan(s)]
        if len(s): R[("human flagged% " if k.startswith("bona_") else "fake caught% ") + k] = float(100 * np.mean(s < thr))
    return R


def selftest():
    """CPU smoke test on synthetic audio: codec pool, a 2-epoch train, scoring."""
    rng = np.random.default_rng(0)
    mk = lambda f, n: [(np.sin(2 * np.pi * f * np.arange(3 * SR) / SR) * 8000 + rng.normal(0, 800, 3 * SR)).astype(np.int16) for _ in range(n)]
    bona, spoof = mk(220, 6), mk(440, 6)
    coded = through_phone(bona[:2], "amr_nb", procs=2)
    assert len(coded) == 2 and len(coded[0]) > SR
    out = os.path.join(tempfile.mkdtemp(), "t.pth")
    train(bona + coded, spoof, bona[:3], spoof[:3], out, epochs=1, steps=2, bs=4)
    det = SpoofDetector(out, "cpu"); r = det.score(bona[0].astype(np.float32) / 32767)
    assert r is not None and 0 <= det.p_spoof(r[0]) <= 1
    try:
        from transformers import Wav2Vec2Config
        cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, conv_dim=(16, 16), conv_stride=(5, 4), conv_kernel=(10, 4), num_feat_extract_layers=2,
                             do_stable_layer_norm=True, feat_extract_norm="layer", num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2)
        o2 = os.path.join(tempfile.mkdtemp(), "s.pth")
        train_ssl(bona + coded, spoof, bona[:3], spoof[:3], o2, steps=2, bs=4, eval_every=2, source=cfg)
        d = SSLDetector(o2, "cpu", source=cfg); r = d.score(bona[0].astype(np.float32) / 32767)
        assert r is not None and 0 <= d.p_spoof(r[0]) <= 1
    except ImportError: print("(transformers missing: SSL check skipped)")
    print("voice_clone selftest ok")


if __name__ == "__main__":
    selftest()
