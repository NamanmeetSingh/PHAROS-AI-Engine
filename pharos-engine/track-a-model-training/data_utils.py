"""
data_utils.py
-------------
Protocol parsing + audio slicing utilities for ASVspoof-style anti-spoofing datasets.

Dataset layout assumed (standard ASVspoof 2019 LA release):

    ASVspoof2019_LA_train/flac/*.flac
    ASVspoof2019_LA_dev/flac/*.flac
    ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt
    ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt

Protocol line format:
    SPEAKER_ID  AUDIO_FILE_NAME  -  SYSTEM_ID  KEY
e.g.
    LA_0079  LA_D_1047731  -  -  bonafide
    LA_0079  LA_D_1047732  -  A01  spoof

For the 2021 LA eval hold-out set, the keys are released separately by the
organizers (not inside the eval package) — point `keys_path` at that file.
"""

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio  # still used for resample + LFCC transforms, just not I/O


@dataclass
class Utterance:
    file_id: str
    path: str
    label: int  # 1 = bonafide, 0 = spoof
    system_id: str


LABEL_MAP = {"bonafide": 1, "spoof": 0}


def parse_protocol(protocol_path: str, audio_dir: str, ext: str = ".flac") -> List[Utterance]:
    """Parse an ASVspoof CM protocol file into a list of Utterance records."""
    utterances = []
    with open(protocol_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, file_id, _, system_id, key = parts[:5]
            if key not in LABEL_MAP:
                continue
            path = os.path.join(audio_dir, file_id + ext)
            utterances.append(
                Utterance(file_id=file_id, path=path, label=LABEL_MAP[key], system_id=system_id)
            )
    return utterances


def parse_2021_keys(keys_path: str, audio_dir: str, ext: str = ".flac") -> List[Utterance]:
    """
    Parse the separately-distributed ASVspoof2021 LA eval keys file.
    Format (per official CM key release):
        SPEAKER_ID  AUDIO_FILE_NAME  CODEC  TRANSMISSION  SYSTEM_ID  KEY  TRIAL  ...
    We only need file_id / system_id / key, so we search columns defensively.
    """
    utterances = []
    with open(keys_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            file_id = parts[1]
            key = next((p for p in parts if p in LABEL_MAP), None)
            if key is None:
                continue
            system_id = parts[4] if len(parts) > 4 else "unknown"
            path = os.path.join(audio_dir, file_id + ext)
            utterances.append(
                Utterance(file_id=file_id, path=path, label=LABEL_MAP[key], system_id=system_id)
            )
    return utterances


def load_waveform(path: str, target_sr: int = 16000) -> torch.Tensor:
    """Load audio, force mono, resample to target_sr. Returns shape (1, T).

    Uses soundfile rather than torchaudio.load: recent torchaudio releases
    moved I/O behind an optional `torchcodec` dependency, which is an extra
    (and occasionally fragile) install. soundfile reads flac/wav natively
    with no extra system deps and covers everything ASVspoof ships.
    """
    data, sr = sf.read(path, dtype="float32", always_2d=True)  # (T, C)
    wav = torch.from_numpy(data.T)  # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav


def slice_rolling_windows(
    wav: torch.Tensor,
    sr: int = 16000,
    window_sec: float = 1.0,
    hop_sec: float = 0.5,
    min_last_window_frac: float = 0.5,
    pad_short: bool = True,
) -> List[torch.Tensor]:
    """
    Slice a (1, T) waveform into overlapping windows matching a production
    pipeline that scores rolling 1s chunks.

    - window_sec / hop_sec: window length and hop, in seconds (hop < window => overlap).
    - Utterances shorter than one window are zero-padded (production pipelines
      must handle short chunks the same way, so we mirror that at train time
      instead of silently dropping them, which would create a train/serve mismatch).
    - A trailing partial window shorter than `min_last_window_frac` of the
      full window is dropped (too little signal to be a meaningful spoof cue).
    """
    win = int(window_sec * sr)
    hop = int(hop_sec * sr)
    T = wav.shape[-1]

    if T == 0:
        return []

    if T <= win:
        if pad_short:
            pad = win - T
            return [torch.nn.functional.pad(wav, (0, pad))]
        return []

    windows = []
    start = 0
    while start < T:
        end = start + win
        chunk = wav[:, start:end]
        if chunk.shape[-1] < win:
            if chunk.shape[-1] / win >= min_last_window_frac:
                chunk = torch.nn.functional.pad(chunk, (0, win - chunk.shape[-1]))
                windows.append(chunk)
            break
        windows.append(chunk)
        start += hop
    return windows
