# Biological Flaw Model — Anti-Spoofing (Vishing Detector)

Upgraded version of the Module 2A task list. All code in this folder is tested
end-to-end on a synthetic mini-dataset (dataset parsing → windowing → feature
extraction → model → both losses → checkpoint export). Point it at real data
and it will run as-is.

## What changed vs. the original task list, and why

1. **Dataset split.** ASVspoof 2021 LA *eval* keys are not bundled in the
   eval package — the organizers released them separately (Zenodo) after the
   challenge. Train/validate on **ASVspoof 2019 LA** (fully labeled,
   `train`/`dev`), and use **2021 LA eval + its separate key file** as your
   final hold-out — that's the partition with the real codec/VoIP/PSTN
   channel effects that actually match your vishing scenario.
2. **Loss: two options, not one.** AM-Softmax (as specified) is implemented,
   plus **OC-Softmax** (One-Class Softmax, Zhang et al. 2021) — built
   specifically for anti-spoofing, and it generalizes better to *unseen*
   spoof types than a symmetric 2-class margin loss, which is your real
   deployment risk (attackers won't use ASVspoof's training-set TTS/VC
   systems). `compare_experiments.py` runs both so you can decide with data.
3. **Feature front-end: two options.** LFCC (as specified) plus **log-CQT**
   as a CQCC substitute — true CQCC has no clean maintained PyTorch
   implementation; log-CQT is what most current anti-spoofing papers
   actually use and captures similar time-frequency resolution behavior.
4. **Metric: EER, not accuracy.** Spoof/bonafide sets are class-imbalanced;
   accuracy can look good while the model is useless at your real operating
   threshold. `metrics.py` computes Equal Error Rate, the standard reported
   number in this literature.
5. **Class-balanced sampling.** ASVspoof train protocols are spoof-heavy.
   `train.py` uses a `WeightedRandomSampler` so minibatches aren't dominated
   by one class.
6. **Train/serve consistency.** Windows are sliced with the *same* rolling
   1s/hop logic your production pipeline uses, including how short clips are
   padded — this is implemented in `data_utils.slice_rolling_windows` and
   reused directly (not re-implemented) at both train and inference time.
7. **Audio I/O via `soundfile`, not `torchaudio.load`.** Recent `torchaudio`
   releases moved decode/encode behind an optional `torchcodec` dependency.
   Using `soundfile` avoids that extra (occasionally fragile) install.

## Files

| File | Purpose |
|---|---|
| `data_utils.py` | Protocol parsing (2019 train/dev + 2021 keys), audio loading, rolling-window slicing |
| `features.py` | LFCC and log-CQT front ends |
| `model.py` | ResNet-18/34 backbone adapted for 1-channel spectrogram input |
| `losses.py` | AM-Softmax and OC-Softmax loss heads |
| `dataset.py` | PyTorch `Dataset` producing (1s chunk, label) pairs |
| `metrics.py` | EER computation |
| `train.py` | Full training loop (single config), checkpoint export |
| `compare_experiments.py` | Sweeps frontend × arch × loss, tabulates dev EER to CSV |

## Setup

```bash
pip install torch torchvision torchaudio soundfile scikit-learn numpy
# optional, only needed for the CQT front end:
pip install nnAudio
```

## Get the data

```bash
# ASVspoof 2019 LA (train/dev, labeled) — for training and model selection
# ASVspoof 2021 LA eval + separately-released keys — for final hold-out testing
# Both are distributed via the official ASVspoof challenge site / Zenodo;
# download links change year to year, so pull the current ones from
# https://www.asvspoof.org/ rather than a hardcoded URL here.
```

Expected layout after extraction:

```
ASVspoof2019_LA_train/flac/*.flac
ASVspoof2019_LA_dev/flac/*.flac
ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt
ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt
ASVspoof2021_LA_eval/flac/*.flac
ASVspoof2021_LA_eval_keys/CM/trial_metadata.txt   # separately released
```

## Step 1 — Quick comparison sweep (pick your best config first)

Run a short sweep (few epochs) across frontend × architecture × loss before
committing to a long final run:

```bash
python compare_experiments.py \
  --train_protocol ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt \
  --train_audio_dir ASVspoof2019_LA_train/flac \
  --dev_protocol   ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt \
  --dev_audio_dir  ASVspoof2019_LA_dev/flac \
  --frontends lfcc cqt \
  --archs resnet18 resnet34 \
  --losses am oc \
  --epochs 5 \
  --out_csv comparison_results.csv
```

This prints a ranked table and writes `comparison_results.csv`. Drop `cqt`
from `--frontends` if you didn't install `nnAudio`.

## Step 2 — Full training run with the winning config

```bash
python train.py \
  --train_protocol ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt \
  --train_audio_dir ASVspoof2019_LA_train/flac \
  --dev_protocol   ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt \
  --dev_audio_dir  ASVspoof2019_LA_dev/flac \
  --frontend lfcc --arch resnet34 --loss oc \
  --epochs 50 --batch_size 32 --lr 3e-4 --amp \
  --out resnet34_lfcc_vishing.pth
```

Best checkpoint (by dev EER) is saved each time it improves, containing
`model_state_dict`, `loss_state_dict`, the run config, and the dev EER.

## Step 3 — Evaluate on the 2021 LA eval hold-out

Reuse `evaluate()` from `train.py` with a loader built from
`parse_2021_keys(...)` instead of `parse_protocol(...)` — same function,
different protocol source, since this is the channel-realistic test you
actually care about for vishing.

## Hyperparameters worth tuning next

- `--window_sec` / `--hop_sec`: shorter windows (e.g. 0.64s) trade context
  for faster/lower-latency scoring; tune to your real pipeline's chunk size.
- AM-Softmax `s`/`m` and OC-Softmax `s`/`m_real`/`m_fake` (edit in
  `losses.py` or expose as CLI args the same way `--loss` is): these control
  margin strictness and are usually the single biggest EER lever after
  frontend/architecture choice.
- `embed_dim`: 128 is a reasonable default; try 256 if you have enough data
  to avoid overfitting the extra capacity.
