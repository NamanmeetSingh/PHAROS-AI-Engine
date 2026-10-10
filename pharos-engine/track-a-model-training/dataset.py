"""
dataset.py
----------
Wraps parsed protocol entries into a PyTorch Dataset that mirrors the
production serving path: load -> slice into rolling 1s chunks -> return raw
waveform chunks (feature extraction happens later, batched, on-GPU, inside
the training loop — much faster than doing torchaudio LFCC per-sample on CPU
in __getitem__).

We flatten (utterance, window_index) into individual dataset items so each
1s chunk is its own training example, inheriting the parent utterance's
label — this matches "the training data should look like what the model
sees in production."
"""

from typing import List

import torch
from torch.utils.data import Dataset

from data_utils import Utterance, load_waveform, slice_rolling_windows


class RollingWindowSpoofDataset(Dataset):
    def __init__(
        self,
        utterances: List[Utterance],
        sample_rate: int = 16000,
        window_sec: float = 1.0,
        hop_sec: float = 0.5,
        cache_index: bool = True,
    ):
        self.utterances = utterances
        self.sample_rate = sample_rate
        self.window_sec = window_sec
        self.hop_sec = hop_sec

        # Pre-compute a flat index of (utterance_idx, n_windows) so __len__ and
        # __getitem__ don't need to re-load audio just to count windows.
        # For very large corpora, replace this with cached window counts from
        # a metadata file instead of loading every file up front.
        self._index = []
        if cache_index:
            for u_idx, utt in enumerate(utterances):
                try:
                    wav = load_waveform(utt.path, target_sr=sample_rate)
                except Exception:
                    continue
                n_windows = len(
                    slice_rolling_windows(wav, sr=sample_rate, window_sec=window_sec, hop_sec=hop_sec)
                )
                for w_idx in range(n_windows):
                    self._index.append((u_idx, w_idx))

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx):
        u_idx, w_idx = self._index[idx]
        utt = self.utterances[u_idx]
        wav = load_waveform(utt.path, target_sr=self.sample_rate)
        windows = slice_rolling_windows(
            wav, sr=self.sample_rate, window_sec=self.window_sec, hop_sec=self.hop_sec
        )
        chunk = windows[w_idx]  # (1, T)
        return chunk, utt.label


def collate_batch(batch):
    wavs = torch.stack([b[0] for b in batch], dim=0)      # (B, 1, T)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return wavs, labels
