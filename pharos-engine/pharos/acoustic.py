"""Phase 2a: voice-clone / synthetic-voice detector (LFCC + ResNet-34 + one-class softmax, the Model 2A design).

Self-contained (torch + torchvision only): the LFCC front-end re-implements torchaudio.transforms.LFCC so the
detector also runs on a CPU laptop; tools/voice_clone.py checks the two agree on Colab. Checkpoint format is the one
track-a-model-training/train.py writes ({model_state_dict, loss_state_dict, config, ...}) plus optional `calib`.
Score = cosine to the bona-fide centre (high = human). Real phone calls are narrowband, so a detector must be trained
on codec-processed audio (tools/telephony_channel.py), and the engine only ever uses it as one weak signal."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

SR = 16000


class LFCC(nn.Module):
    """torchaudio-compatible LFCC: power STFT (512/400/160, hann, centred) -> 128 linear triangular filters ->
    10*log10 with an 80 dB floor below the per-clip maximum -> orthonormal DCT-II keeping 60 -> per-clip standardisation."""
    def __init__(self, n_fft=512, win=400, hop=160, n_filter=128, n_lfcc=60, sr=SR):
        super().__init__()
        self.n_fft, self.win, self.hop = n_fft, win, hop
        self.register_buffer("window", torch.hann_window(win))
        n_freq = n_fft // 2 + 1
        all_f = torch.linspace(0, sr // 2, n_freq)
        f_pts = torch.linspace(0.0, sr // 2, n_filter + 2)
        diff = f_pts[1:] - f_pts[:-1]
        slopes = f_pts.unsqueeze(0) - all_f.unsqueeze(1)
        fb = torch.max(torch.zeros(1), torch.min(-slopes[:, :-2] / diff[:-1], slopes[:, 2:] / diff[1:]))
        self.register_buffer("fb", fb)                                  # (n_freq, n_filter)
        n = torch.arange(float(n_filter)); k = torch.arange(float(n_lfcc)).unsqueeze(1)
        dct = torch.cos(math.pi / n_filter * (n + 0.5) * k)
        dct[0] *= 1.0 / math.sqrt(2.0); dct *= math.sqrt(2.0 / n_filter)
        self.register_buffer("dct", dct.t().contiguous())               # (n_filter, n_lfcc)

    def forward(self, wav):                                             # (B, 1, T) -> (B, 1, n_lfcc, frames)
        x = wav.squeeze(1)
        spec = torch.stft(x, self.n_fft, self.hop, self.win, self.window, center=True, pad_mode="reflect", return_complex=True).abs() ** 2
        mel = torch.matmul(spec.transpose(1, 2), self.fb)               # (B, frames, n_filter)
        db = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        db = torch.max(db, (db.amax(dim=(1, 2), keepdim=True) - 80.0))
        f = torch.matmul(db, self.dct).transpose(1, 2).unsqueeze(1)    # (B, 1, n_lfcc, frames)
        return (f - f.mean(dim=(-2, -1), keepdim=True)) / (f.std(dim=(-2, -1), keepdim=True) + 1e-5)


class SpoofResNet(nn.Module):
    def __init__(self, arch="resnet34", embed_dim=128):
        super().__init__()
        b = tvm.resnet34(weights=None) if arch == "resnet34" else tvm.resnet18(weights=None)
        b.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        feat = b.fc.in_features; b.fc = nn.Identity()
        self.backbone, self.embed, self.bn_embed = b, nn.Linear(feat, embed_dim), nn.BatchNorm1d(embed_dim)

    def forward(self, x):
        return self.bn_embed(self.embed(self.backbone(x)))


class OCSoftmax(nn.Module):
    """One-class softmax (label 1 = bona fide). Score = cosine to the centre."""
    def __init__(self, embed_dim=128, s=20.0, m_real=0.9, m_fake=0.2):
        super().__init__()
        self.s, self.m_real, self.m_fake = s, m_real, m_fake
        self.center = nn.Parameter(torch.randn(1, embed_dim))

    def forward(self, emb, labels):
        cos = (F.normalize(emb, dim=1) @ F.normalize(self.center, dim=1).t()).squeeze(1)
        real = labels == 1
        margin = torch.where(real, torch.full_like(cos, self.m_real), torch.full_like(cos, self.m_fake))
        sign = torch.where(real, torch.ones_like(cos), -torch.ones_like(cos))
        return F.softplus(self.s * sign * (margin - cos)).mean(), cos


def voiced(pcm, frame=400, floor_db=-45.0, rel_db=35.0):
    """Drop silence: ASVspoof's silence lengths differ between human and fake speech, which a model can latch onto,
    and phone calls are full of pauses. Keeps 25 ms frames within rel_db of the loudest and above floor_db."""
    n = len(pcm) // frame
    if n == 0: return pcm[:0]
    fr = pcm[: n * frame].reshape(n, frame).astype(np.float64)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    keep = (db > max(floor_db, db.max() - rel_db))
    return fr[keep].reshape(-1).astype(np.float32)


def windows(pcm, win=SR, hop=SR // 2, max_windows=12):
    if len(pcm) < win: return np.zeros((0, win), dtype=np.float32)
    idx = range(0, len(pcm) - win + 1, hop)
    return np.stack([pcm[i:i + win] for i in list(idx)[:max_windows]])


class SpoofDetector:
    """score(pcm16k) -> (cosine to the human centre, n windows) or None when under 1 s of speech.
    p_spoof(cos) uses the logistic calibration stored in the checkpoint (fit on codec-processed dev data)."""
    def __init__(self, ckpt, device="cpu"):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        self.dev = device
        self.frontend = LFCC().to(device).eval()
        self.model = SpoofResNet(cfg.get("arch", "resnet34"), cfg.get("embed_dim", 128)).to(device).eval()
        self.model.load_state_dict(ck["model_state_dict"])
        self.center = F.normalize(ck["loss_state_dict"]["center"].to(device), dim=1)
        thr, cal = ck.get("threshold"), ck.get("calib")
        if thr is not None: self.calib = (-10.0, 10.0 * float(thr))              # anchored at the dev EER threshold
        elif cal and -1.0 < -cal[1] / cal[0] < 1.0: self.calib = tuple(cal)
        else: self.calib = (-10.0, 3.7)                                          # old logistic fit crossed 0.5 beyond cos = 1: use the first phone-trained run's threshold 0.37

    @torch.no_grad()
    def score(self, pcm):
        w = windows(voiced(pcm))
        if len(w) == 0: return None
        x = torch.from_numpy(w).unsqueeze(1).to(self.dev)
        cos = (F.normalize(self.model(self.frontend(x)), dim=1) @ self.center.t()).squeeze(1)
        return float(cos.mean()), len(w)

    def p_spoof(self, cos):
        return float(1.0 / (1.0 + math.exp(-(self.calib[0] * cos + self.calib[1]))))


class SSLNet(nn.Module):
    """Fine-tuned self-supervised speech model (XLS-R 300M, multilingual) + learned layer weights + mean/std pooling + small head.
    forward(wav (B, T) float 16 kHz) -> logit, HIGH = human (same convention as the CNN's cosine). `source` = HF model id, or a
    Wav2Vec2Config (tests build a tiny random one offline)."""
    def __init__(self, source="facebook/wav2vec2-xls-r-300m", pretrained=True):
        """pretrained=False builds the architecture from the config only (the checkpoint carries every weight): inference needs no 1.3 GB download."""
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        if not isinstance(source, Wav2Vec2Config) and not pretrained: source = Wav2Vec2Config.from_pretrained(source)
        self.ssl = Wav2Vec2Model(source) if isinstance(source, Wav2Vec2Config) else Wav2Vec2Model.from_pretrained(source)
        n, h = self.ssl.config.num_hidden_layers + 1, self.ssl.config.hidden_size
        self.layer_w = nn.Parameter(torch.zeros(n))
        self.head = nn.Sequential(nn.Linear(2 * h, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, wav):
        wav = (wav - wav.mean(1, keepdim=True)) / (wav.std(1, keepdim=True) + 1e-5)
        hs = self.ssl(wav, output_hidden_states=True).hidden_states
        w = torch.softmax(self.layer_w, 0)
        x = sum(wi * h for wi, h in zip(w, hs))
        return self.head(torch.cat([x.mean(1), x.std(1)], dim=1)).squeeze(1)


class SSLDetector:
    """Same interface as SpoofDetector (score -> (human-ness, n windows), p_spoof) so the engine can use either."""
    WIN = 2 * SR

    def __init__(self, ckpt, device="cpu", source=None):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.dev = device
        if ck.get("kind") == "xlsr-gat":                       # XLS-R + graph-attention back-end (pharos/ssl_gat.py)
            from .ssl_gat import SSLGraphNet
            self.net = SSLGraphNet(source or ck.get("source", "facebook/wav2vec2-xls-r-300m"), pretrained=False)
        else: self.net = SSLNet(source or ck.get("source", "facebook/wav2vec2-xls-r-300m"), pretrained=False)
        self.net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}); self.net.to(device).eval()
        if device == "cuda": self.net.half()
        self.thr = float(ck.get("threshold", 0.0))

    @torch.no_grad()
    def score(self, pcm):
        w = windows(voiced(pcm), self.WIN, SR, 8)
        if len(w) == 0: return None
        x = torch.from_numpy(w).to(self.dev)
        return float(self.net(x.half() if self.dev == "cuda" else x).float().mean()), len(w)

    def p_spoof(self, s):
        return float(1.0 / (1.0 + math.exp(max(-30.0, min(30.0, s - self.thr)))))   # 0.5 at the dev EER threshold


def load_detector(path, device="cpu"):
    """SpoofDetector for the CNN checkpoints, SSLDetector for the XLS-R ones, plain or with the graph-attention back-end (decided by the checkpoint's `kind`)."""
    kind = torch.load(path, map_location="cpu", weights_only=False).get("kind", "cnn")
    return SSLDetector(path, device) if kind in ("xlsr", "xlsr-gat") else SpoofDetector(path, device)


def selftest():
    torch.manual_seed(0)
    x = torch.randn(2, 1, SR) * 0.1
    f = LFCC()(x)
    assert f.shape == (2, 1, 60, 101), f.shape
    assert abs(float(f.mean())) < 1e-4 and abs(float(f[0].std()) - 1) < 1e-2
    m = SpoofResNet().eval(); e = m(f)
    assert e.shape == (2, 128)
    loss, cos = OCSoftmax()(e, torch.tensor([1, 0])); assert loss.item() > 0 and cos.shape == (2,)
    sil = np.concatenate([np.zeros(8000, np.float32), (np.random.randn(16000) * 0.1).astype(np.float32), np.zeros(8000, np.float32)])
    assert abs(len(voiced(sil)) - 16000) <= 800, len(voiced(sil))
    assert windows(np.zeros(SR * 3, np.float32)).shape == (5, SR)
    try:
        from transformers import Wav2Vec2Config
        cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, conv_dim=(16, 16), conv_stride=(5, 4), conv_kernel=(10, 4), num_feat_extract_layers=2,
                             do_stable_layer_norm=True, feat_extract_norm="layer", num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2)
        net = SSLNet(cfg); y = net(torch.randn(3, SR))
        assert y.shape == (3,); y.sum().backward()
    except ImportError: print("(transformers missing: SSL check skipped)")
    print("acoustic selftest ok")


if __name__ == "__main__":
    selftest()
