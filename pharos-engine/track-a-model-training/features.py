"""
features.py
------------
Two interchangeable front-ends so you can compare them (per your request for
multiple approaches):

  1. LFCC  - the one specified in the task list, via torchaudio. Linear-scale
             cepstral coefficients are the historical ASVspoof-baseline feature
             and are good at capturing the high-frequency artifacts that
             vocoder-based spoofing leaves behind.

  2. LogCQT - log-magnitude Constant-Q Transform. This is the practical,
             fully-Torch substitute for CQCC (true CQCC needs a discrete
             cosine transform on non-uniformly-spaced CQT bins and has no
             clean maintained Torch implementation). Log-CQT is what most
             post-2020 anti-spoofing papers actually report results with,
             and it tends to be more robust to the codec/telephony
             degradations you're targeting than LFCC alone.

Both return a (1, n_coeff, n_frames) tensor ready to feed to a 2D-conv model.
"""

import torch
import torch.nn as nn
import torchaudio


class LFCCFrontend(nn.Module):
    def __init__(self, sample_rate: int = 16000, n_lfcc: int = 60, n_filter: int = 128):
        super().__init__()
        self.extractor = torchaudio.transforms.LFCC(
            sample_rate=sample_rate,
            n_lfcc=n_lfcc,
            n_filter=n_filter,
            speckwargs={
                "n_fft": 512,
                "win_length": 400,   # 25 ms @ 16kHz
                "hop_length": 160,   # 10 ms @ 16kHz
            },
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: (B, 1, T) -> (B, 1, n_lfcc, n_frames)
        feats = self.extractor(wav)
        feats = _instance_norm(feats)
        return feats


class LogCQTFrontend(nn.Module):
    def __init__(self, sample_rate: int = 16000, hop_length: int = 160, n_bins: int = 96,
                 bins_per_octave: int = 12):
        super().__init__()
        try:
            from nnAudio.features.cqt import CQT
        except ImportError as e:
            raise ImportError(
                "LogCQTFrontend requires nnAudio: pip install nnAudio"
            ) from e
        self.cqt = CQT(
            sr=sample_rate,
            hop_length=hop_length,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
            output_format="Magnitude",
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: (B, 1, T) -> squeeze to (B, T) for nnAudio
        x = wav.squeeze(1)
        mag = self.cqt(x)                 # (B, n_bins, n_frames)
        log_mag = torch.log1p(mag)
        log_mag = log_mag.unsqueeze(1)    # (B, 1, n_bins, n_frames)
        return _instance_norm(log_mag)


def _instance_norm(feats: torch.Tensor) -> torch.Tensor:
    """Per-utterance mean/var normalization — stabilizes training a lot more
    than leaving raw LFCC/CQT magnitudes unnormalized."""
    mean = feats.mean(dim=(-2, -1), keepdim=True)
    std = feats.std(dim=(-2, -1), keepdim=True) + 1e-5
    return (feats - mean) / std


def build_frontend(name: str, sample_rate: int = 16000) -> nn.Module:
    name = name.lower()
    if name == "lfcc":
        return LFCCFrontend(sample_rate=sample_rate)
    if name in ("cqt", "logcqt", "cqcc"):
        return LogCQTFrontend(sample_rate=sample_rate)
    raise ValueError(f"Unknown frontend: {name}")
