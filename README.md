# PHAROS AI Engine

**PHAROS** (Phoning Hazards and Real-time Operational Security) detects voice-phishing calls in English, Hindi and Punjabi while the call is happening. This repository is the **AI engine**. The Android app that captures the call and shows the alert is a separate repository ([PHAROS app](https://github.com/Arora-Janak-1005/PHAROS)).

```
phone ── 3 s audio chunks over https ──► server.py
   │                                       1  voice activity (Silero)            silent chunks are dropped
   │                                       2a voice check (XLS-R, calibrated)    only boosts an already suspicious call
   │                                       2b speech to text (Whisper large-v3 + AI4Bharat IndicConformer)
   │                                       3  intent: TF-IDF + keyword rules + retrieval of known scam windows
   │                                          optional committee: dense embeddings, MuRIL, stacked meta-learner
   │                                       4  rolling fusion over the call        safe -> warn -> scam
   ◄─────────── level, reason, evidence ───┘
        Real scam / False alarm ─────────► retrieval memory grows, alert sensitivity adapts, head weights update
```

## Where things are

| Path | What |
|---|---|
| [`pharos-engine/`](pharos-engine/) | The engine: `pharos/` (modules), `server.py`, `train/`, `colab/`, `tools/`, `data-v2/` (dialogue corpus) |
| [`pharos-engine/ENGINE.md`](pharos-engine/ENGINE.md) | Design, every measured result with its caveats, known gaps |
| [`pharos-engine/DEPLOY.md`](pharos-engine/DEPLOY.md) | Running it for the app |
| [`DEMO.md`](DEMO.md) | Demo-day runbook: training, starting the server, rehearsal, fallbacks |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed and why |
| `Recordings/` | Labels, event times and transcripts of the team's role-played calls (the audio is not in git) |
| `*.ipynb` at the top level | Early prototype notebooks, kept for history; the engine does not use them |

## Set up

Trained models are **not** in git. Train them first (CPU, some minutes), from `pharos-engine/`:

```bash
pip install -r requirements-server.txt sklearn-crfsuite
python train/train_intent.py --extra data-v2/asr_roundtrip.jsonl --save models/intent.joblib
python train/train_intent.py --no-mirrors --extra data-v2/asr_roundtrip.jsonl --save models/intent_nomirrors_asr.joblib   # for honest tests on the real recordings
python train/train_ner.py --save models/ner.joblib
```

Check it:

```bash
python -m pharos.fusion                # every module in pharos/ with a self-test runs this way
python train/smoke_engine_full.py      # end to end, offline
```

The voice-check weights are not in git either (too large, and training them needs a GPU). `colab/09_train_all.ipynb` trains them in one **Run all** (phone CNN `voice_v2.pth`, fine-tuned XLS-R `voice_ssl.pth` and its calibrated threshold), downloads the training data onto the Colab runtime itself, and saves to `Drive/asvspoof/`, where notebook `02` finds them. Without them the voice check is off. The same notebook then trains the MuRIL and BGE-m3 members.

## Run it for a live call

Speech recognition needs a GPU to keep up (a laptop CPU takes about as long as the audio itself).

1. `python tools/make_bundle.py --with-model` writes `../pharos-engine.zip`.
2. In Colab (T4 GPU) run `colab/02_engine_server.ipynb`: upload the zip, log in to Hugging Face (IndicConformer is gated), allow the Drive mount, start the server.
3. It prints an address and an access token, only after checking that the public address accepts that token. In the app: Preferences > AI engine > enter both > **Save & test connection**.
4. Start it about 10 minutes before you need it. The address changes on every run.

## Learning from the user

The app's **Real scam / False alarm** buttons do three things on the server: the confirmed windows join the retrieval memory, the alert threshold adapts to the user (`pharos/feedback.py`), and with `PHAROS_ONLINE=1` the intent heads change their weights (`pharos/online.py`: pull towards the offline weights, replay of training data, a bounded step, a held-out validation gate, numbered versions, rollback through `POST /v1/online/rollback`). Periodically, `train/retrain_from_feedback.py` refits the whole model from the stored feedback and promotes it only if cross-validation says it is no worse. Digits are scrubbed before any window is stored.

What the simulation says, plainly: the **retrieval memory** is what improves results (benign calls alerted fell from 34/203 to 16/203 on a replayed stream, an upper bound because stories repeat in it). The **weight updates** did not add a measurable gain at safe settings; their safeguards are what stop wrong answers from damaging the model.

## Optional models

| Switch | Needs | Status |
|---|---|---|
| `models/ner.joblib` (on when present; `PHAROS_NER=0` off) | `train/train_ner.py` | Measured, used as alert evidence |
| `PHAROS_ONLINE=1` | a model with a replay memory (`train_intent.py` saves one) | Measured, safe; on in the demo notebook |
| `PHAROS_ENSEMBLE=<folder>` (`USE_ENSEMBLE` in notebook `02`) | `colab/07_advanced_models.ipynb` or `09` | Off. TF-IDF + e5-small was measured and not enabled; BGE-m3 and e5-small alone are below the shipped model (`ENGINE.md`). No combined result with BGE-m3 or MuRIL yet. Enable only if the notebook's table beats TF-IDF |
| a voice checkpoint of kind `xlsr-gat` | `colab/08_voice_gat.ipynb` | Not yet trained |

Speaker tracking (`pharos/speaker.py`) and eGeMAPS urgency (`pharos/egemaps.py`) are implemented and evaluated but deliberately not connected: neither separated what it needed to on the real recordings.

## Read before trusting the numbers

The dialogue corpus is synthetic text by one author. Its Hindi and Punjabi were written with AI help and not reviewed by a native speaker. There are only ten real recordings, all role-played. See the known gaps in [`ENGINE.md`](pharos-engine/ENGINE.md).
