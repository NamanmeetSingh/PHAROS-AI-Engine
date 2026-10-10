"""
model.py
--------
ResNet-18/34 backbone (torchvision), adapted for single-channel
LFCC/CQT input, feeding a normalized embedding used by the margin-loss heads
in losses.py.

Note: we do NOT put a plain nn.Linear(., 2) classifier on the end, because
both AM-Softmax and OC-Softmax operate on cosine similarity between an
embedding and class weight vectors, computed inside the loss module. The
backbone's only job is to produce a good embedding.
"""

import torch
import torch.nn as nn
import torchvision.models as tvm


class SpoofResNet(nn.Module):
    def __init__(self, arch: str = "resnet34", embed_dim: int = 128, in_channels: int = 1):
        super().__init__()
        arch = arch.lower()
        if arch == "resnet18":
            backbone = tvm.resnet18(weights=None)
        elif arch == "resnet34":
            backbone = tvm.resnet34(weights=None)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        # Adapt first conv for 1-channel spectrogram input instead of 3-channel RGB.
        backbone.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()  # strip classification head, keep pooled features
        self.backbone = backbone
        self.embed = nn.Linear(feat_dim, embed_dim)
        self.bn_embed = nn.BatchNorm1d(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, n_coeff, n_frames)
        feats = self.backbone(x)          # (B, feat_dim)
        emb = self.embed(feats)
        emb = self.bn_embed(emb)
        return emb                        # unnormalized embedding; loss heads normalize


def build_model(arch: str = "resnet34", embed_dim: int = 128) -> nn.Module:
    return SpoofResNet(arch=arch, embed_dim=embed_dim)
