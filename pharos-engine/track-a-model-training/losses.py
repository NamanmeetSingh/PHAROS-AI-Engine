"""
losses.py
---------
Two loss heads to compare head-to-head, both consuming the raw embedding
from model.py:

1. AMSoftmaxLoss  - as specified in the task list. Standard 2-class
   (bonafide vs spoof) additive-margin softmax:

        L = -1/N * sum_i log( e^{s(cos(theta_yi) - m)} /
                               [e^{s(cos(theta_yi) - m)} + sum_{j != yi} e^{s cos(theta_j)}] )

2. OCSoftmaxLoss - One-Class Softmax (Zhang, Yang, Wang, "One-class learning
   towards synthetic voice spoofing detection", 2021). Purpose-built for
   anti-spoofing: it defines a single compact target region for the
   BONAFIDE class only, and pushes every spoof embedding (seen or unseen
   attack type) outside a margin from that single center. This generalizes
   better to spoof types not seen during training than a symmetric 2-class
   margin loss, which is the exact failure mode you care about for vishing
   (attackers won't be using ASVspoof's training-set TTS/VC systems).

Both losses return (loss, logits) where logits can be thresholded / used to
compute EER via metrics.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AMSoftmaxLoss(nn.Module):
    def __init__(self, embed_dim: int = 128, n_classes: int = 2, s: float = 20.0, m: float = 0.35):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(n_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        x = F.normalize(embeddings, dim=1)
        w = F.normalize(self.weight, dim=1)
        cos_theta = x @ w.t()                          # (B, n_classes)
        cos_theta = cos_theta.clamp(-1 + 1e-7, 1 - 1e-7)

        one_hot = F.one_hot(labels, num_classes=cos_theta.size(1)).float()
        margin_logits = cos_theta - one_hot * self.m
        logits = self.s * margin_logits

        loss = F.cross_entropy(logits, labels)
        return loss, logits


class OCSoftmaxLoss(nn.Module):
    """
    One-Class Softmax. label convention: 1 = bonafide (target class), 0 = spoof.
    Learns a single center direction w0 for "genuine human speech".
    """

    def __init__(self, embed_dim: int = 128, s: float = 20.0, m_real: float = 0.9, m_fake: float = 0.2):
        super().__init__()
        self.s = s
        self.m_real = m_real   # margin pulling bonafide toward the center
        self.m_fake = m_fake   # margin pushing spoof away from the center
        self.center = nn.Parameter(torch.randn(1, embed_dim))
        nn.init.xavier_uniform_(self.center)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        x = F.normalize(embeddings, dim=1)
        w0 = F.normalize(self.center, dim=1)
        cos_theta = (x @ w0.t()).squeeze(1)             # (B,) in [-1, 1]

        is_bonafide = (labels == 1)
        margin = torch.where(is_bonafide, self.m_real, self.m_fake)
        sign = torch.where(is_bonafide, torch.ones_like(margin), -torch.ones_like(margin))

        # score is pushed to be > margin for real, < margin for fake, scaled by s
        scores = self.s * sign * (margin - cos_theta) * -1  # rearranged below for stability
        # Standard OC-Softmax formulation (softplus-based, numerically stable):
        loss = F.softplus(self.s * sign * (margin - cos_theta)).mean()

        # for downstream EER / thresholding: higher score = more bonafide-like
        detection_score = cos_theta
        return loss, detection_score


def build_loss(name: str, embed_dim: int = 128, **kwargs) -> nn.Module:
    name = name.lower()
    if name in ("am", "amsoftmax", "am-softmax"):
        return AMSoftmaxLoss(embed_dim=embed_dim, **kwargs)
    if name in ("oc", "ocsoftmax", "oc-softmax"):
        return OCSoftmaxLoss(embed_dim=embed_dim, **kwargs)
    raise ValueError(f"Unknown loss: {name}")
