"""
metrics.py
----------
Accuracy is close to meaningless here: bonafide/spoof sets are imbalanced and
a model can look "accurate" while being useless at the actual operating
threshold you'll deploy. The standard anti-spoofing metric is Equal Error
Rate (EER) — the point where false-accept rate (spoof passed as bonafide) and
false-reject rate (bonafide flagged as spoof) are equal. Lower is better.
"""

import numpy as np
from sklearn.metrics import roc_curve


def compute_eer(bonafide_scores: np.ndarray, spoof_scores: np.ndarray) -> float:
    """
    bonafide_scores: detector scores for bonafide trials (higher = more bonafide-like)
    spoof_scores:    detector scores for spoof trials (higher = more bonafide-like)
    Returns EER as a fraction (multiply by 100 for %).
    """
    labels = np.concatenate([np.ones_like(bonafide_scores), np.zeros_like(spoof_scores)])
    scores = np.concatenate([bonafide_scores, spoof_scores])

    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr

    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fnr[idx] + fpr[idx]) / 2.0
    return float(eer)
