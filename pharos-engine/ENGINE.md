# PHAROS engine (v2): what exists, how to run it, what it measured

How to deploy and operate it: `DEPLOY.md`. Audio chunks in -> verdict (`safe | warn | scam`, score, reason, evidence) out. Follows the team's hand-drawn 4-phase diagram box for box (nothing in it was dropped; the
items marked **added** go beyond it):

| Diagram box | Status | Code |
|---|---|---|
| Phase 1: audio buffer (streamed) | done: the Android app buffers and cuts 3 / 5 / 10 s chunks (optional 1 s overlap), one worker thread so a slow engine never drops audio | app `ChunkAssembler`, `EngineSink` |
| Phase 1: VAD (pruning step) | **done**: Silero VAD (bundled in faster-whisper) prunes chunks without speech before ASR, voice, urgency and fusion; the verdict is left unchanged. 18 ms per chunk | `pharos/vad.py` |
| Phase 2: chunking -> acoustic and semantic branches | done: the same chunk goes to both branches | `pharos/engine.py` |
| Phase 2a: streaming diarization | cellular: **exact**, the app records the other party and the user as separate channels (measured: 0.000 correlation, -30 dB vs -96 dB leakage). Mixed audio (VoIP): a lightweight online two-speaker labeller, **experimental** (74 % of speech time on the one real call with ground truth, baseline 52 %); a neural speaker embedding is the real fix and needs a model download. Not wired into the engine yet | `pharos/diarize.py` |
| Phase 2a: voice cloning and synthetic detection (LFCC) | **done as a weak signal**: phone-trained LFCC-CNN, and a fine-tuned XLS-R detector with its threshold chosen on real calls (results below). It only boosts a call the text already finds suspicious | `pharos/acoustic.py`, `tools/voice_clone.py`, `colab/03`, `05`, `06` |
| Phase 2a: acoustic urgency | **built, explanation-only**: speaker-relative prosody (syllable rate, pitch, loudness vs the caller's own first chunks), no training. The old RAVDESS model does not transfer to phone speech and there is no labelled call data, so on the 10 real calls it does not separate scam from benign (see gaps); it adds "the caller's voice got faster, higher-pitched, louder than earlier" to an alert but never raises one | `pharos/prosody.py` |
| Phase 2b / 3: code-switched streaming STT | **chosen by a bake-off**: Whisper large-v3 for English + language detection, AI4Bharat IndicConformer for Hindi/Punjabi; Whisper's Urdu-script output is dropped. "Streaming" = 3-10 s micro-batches (about 0.9 s processing per 5 s chunk on a T4); token-level streaming ASR is not built | `pharos/asr.py` (`Hybrid`), `tools/asr_bakeoff.py` |
| Phase 3: keyword L1 | done: word-boundary patterns, negation guards ("we never ask for your OTP"), benign-context cues | `pharos/l1.py` |
| Phase 3: RAG-powered matrix L2 (with its self-loop) | done as nearest-known-scam/benign retrieval (TF-IDF, leave-one-story-out while training). **Added: the dotted loop** - a call the user confirms as a scam or a false alarm adds its most telling windows to the knowledge base (`kb_live.json`, survives restarts) | `pharos/intent.py` (`add_kb`), `pharos/engine.py` (`learn`) |
| Phase 3: intent classifier | done: TF-IDF + L1 + L2 features, logistic regression, trained on written text AND on text as the ASR really outputs it (TTS -> phone codec -> ASR) | `pharos/intent.py`, `train/train_intent.py` |
| Phase 4: time-series fusion model (rolling, with its loop) | done: smoothing + peak memory + distinct-tactic count + victim-compliance escalation + latch + voice boost. **Added: a learned alternative was trained and compared** (gradient boosting over the same rolling features, grouped by story): it lost on the weighted cost (541 vs 473) so the hand-tuned fusion stays | `pharos/fusion.py`, `train/train_fusion.py` |
| Reinforcement learning | **built small**: 3-armed Thompson-sampling bandit over threshold presets (cautious/balanced/sensitive), rewarded by the user's "real scam / false alarm" button (graded reward, credited once per call, also if pressed while the call's last chunks are still queued) | `pharos/feedback.py`, server `/v1/feedback` (`PHAROS_ADAPT=1`) |
| Explainability factor | the alert carries: the tactics heard in words, **`based on: "..."`** (occlusion: the stretch of speech whose removal lowers the model's log-odds most; works in Hindi/Punjabi), the keyword phrases matched, the nearest known scam, and the voice/urgency notes. Shown in the notification and the dashboard | `pharos/engine.py`, `pharos/intent.py` (`key_phrase`) |

## What is distinctive here (and what is not)

Building blocks that are standard and not claimed as new: Whisper, Silero VAD, a TF-IDF + logistic-regression text model, ResNet/XLS-R spoof detectors, Thompson sampling. What the team built on top, each with its evidence:

1. **A time-aware evaluation: "was the victim warned before they complied, and how long after the first risky ask?"** Every dialogue carries `first_risk_turn` and `compromise_turn`; the headline metrics are alert-before-compromise and time-to-alert, not call-level accuracy. 475 grouped-CV dialogues plus 10 real calls (one with a real compromise).
2. **The phone channel and the real ASR inside the training loop.** Dialogues are spoken (TTS), passed through simulated AMR/GSM/Opus/G.711, transcribed by the deployed ASR, and the text model is trained on that output. Ablation: training on the ASR-style dialogues of *other* stories lifts scam recall on ASR text from 88 % to 95 % (97 -> 104 of 110), and corrupted training copies add 2 more.
3. **Code-switched Indian-language routing chosen by measurement.** Hybrid Whisper (language detection, English) + IndicConformer (Hindi/Punjabi), a per-call language vote, and the Urdu-script fix; on telephone-coded speech Hindi WER 30 % -> 11 % and Punjabi 80 % -> 26 % versus Whisper large-v3.
4. **Two-channel capture on a privileged phone:** the other party and the user arrive as separate tracks (diarization for free), which also gives a victim-compliance cue from the user's own channel (built; its benefit is not measurable in the synthetic evaluation, see ablations).
5. **Voice-clone detection calibrated on real telephone speech, with the negative result kept.** A detector with 12 % EER on the 2021 telephone benchmark flagged 89 % of the team's real call chunks at its benchmark threshold; the threshold chosen on real calls costs recall on some fakes (table below). Most published detectors stop at the benchmark number.
6. **Micro-batch streaming with overlap de-duplication, measured over the real network.** 3 s chunks with 1 s overlap reach SCAM on average 3.7 s sooner than 5 s chunks and 11 s sooner than 10 s chunks (table below).
7. **A closed loop that learns from the user:** the Real scam / False alarm buttons tune the alert thresholds (bandit) and grow the retrieval memory; every alert states what it is based on (occlusion-based key phrase, matched tactics, nearest known scam).

Limits to state alongside any claim: the text data are synthetic and written by one author (Hindi/Punjabi unreviewed by a native speaker); only 10 real calls (7 scam, 3 not, English-led, one mixed track each); the learning loop has only been exercised by simulation and a few test presses; no live-call test yet.

## v2.2 additions: the advanced models of the original design, added next to the existing ones (2026-10-13 to 15)

Nothing was replaced. Every new part is optional, is switched on by a file or an environment variable, and the engine behaves exactly as before without them (`python -m pharos.engine` and `train/smoke_engine_full.py` check both paths).

| Part of the original design | Code | Status and evidence |
|---|---|---|
| Fine-tuned MuRIL / XLM-R intent classifier (multi-label, 9 sigmoid outputs: risk >= 2, risk == 3, 7 tactics) | `pharos/transformer_intent.py`, `train/train_transformer_intent.py` | **Built; fine-tuned once on a T4 (1 December), not yet compared on equal terms.** Only the last of its five test splits was kept in the saved notebook output: window AUC 0.914, precision 0.77, recall 0.86 (speakers separated, clean text, 1072 windows); with simulated recognition errors 0.895 / 0.77 / 0.83. One split cannot be set against a five-split mean, no combined table was produced, and the trained weights were not copied off the Colab runtime. MuRIL reads Hindi, Punjabi and Hinglish windows without a single unknown token (about 110 tokens per 60-word window). Raw MuRIL embeddings are nearly identical for any two sentences (cosine about 0.99), so it is useful only fine-tuned |
| Dense multilingual retrieval (BGE-m3 + vector store) | `pharos/dense.py`, `train/oof_dense.py` | **Built; BGE-m3 cross-validated on a T4 (1 December). On its own it is worse than the shipped TF-IDF model** (table below). `VectorStore` is exact cosine search (a few 10^4 rows: exact is cheaper and more reliable than an approximate index); a Qdrant/Milvus server was not added. Retrieval is leave-call-out |
| Zero-shot tactic prototypes (needs no labelled data) | `pharos/prototypes.py`, `DenseIntent` | Built: 94 prototype sentences (en, Hinglish, hi, pa; Hindi/Punjabi not reviewed by a native speaker), best-matching span per tactic, calibrated by the same logistic heads. Not yet measured |
| Stacked committee with disagreement as uncertainty | `pharos/ensemble.py`, `train/train_ensemble.py` | Built; the pipeline (alignment, grouped stacking, per-system fusion tuning, ablations, saving) is verified. **The committee is enabled only if its table beats the TF-IDF member.** Check with a deliberately non-semantic stand-in member: the meta-learner gave it weight 0.09 and the stack was still not better than TF-IDF alone (ASR-style benign calls warned 36/136 vs 26/136, scam flagged 104/110 for both), i.e. a weak member can hurt even with a small weight |
| NER (entities of an alert) | `pharos/entities.py`, `train/train_ner.py`, `models/ner.joblib` | **Built and measured** on the 281 gold entities of the dialogue corpus (ORG 102, AMOUNT 99, DOC 40, CRED 21, TOOL 20; all five language forms), grouped 5-fold, exact span + type: gazetteer only F1 0.344; CRF without gazetteer features P 0.81 R 0.52 F1 0.629; **CRF + cross-fitted fuzzy gazetteer P 0.78 R 0.55 F1 0.646**. Recall on entity strings never seen in training: 43 % (gazetteer alone 12 %). The gazetteer must be cross-fitted: with a gazetteer built from the same training annotations the CRF trusted it blindly and unseen-name recall fell from 41 % to 17 %. Precision is a lower bound (the gold marks the telling entities, not every bank name). Used as evidence only (`mentions: AnyDesk (app), ...`) |
| Learning on the go: the weights change from the user's answers | `pharos/online.py`, `train/simulate_online.py`, `train/add_replay.py` | **Built, tested and measured; it works as designed and does not help on this benchmark, so it is OFF by default** (`PHAROS_ONLINE=1`). See the next section |
| Neural speaker embeddings (WavLM-SV) for mixed-audio diarisation, voice-handoff and d-vector variance | `pharos/speaker.py`, `train/eval_speaker.py` | **Built and measured on the one real two-party call; not better where it matters and not wired into the engine.** Frame accuracy (share of single-speaker speech labelled with the right person): hand-made spectral labeller 0.704, WavLM-SV + 2-means re-clustering 0.757 once the whole call was heard but 0.565 as labels are emitted online, baseline 0.55. The handoff detector fired 3 times on two genuine people, and a swap test (the other party's voice, then the user's on the same line) gave a 2-means silhouette no higher than one voice alone (0.16-0.21 vs 0.21-0.34), so on narrowband phone speech these embeddings cannot tell "a second voice appeared"; it is off by default and nothing depends on it. The d-vector variance idea of the design is unvalidated (no synthetic voices available here) |
| eGeMAPS (OpenSMILE) urgency, speaker-relative, no labels needed | `pharos/egemaps.py`, `train/eval_egemaps.py`, `models/egemaps_prior.json` | **Built and measured; does not separate scam from genuine calls, so it is not wired into the engine.** On the 10 real recordings (leave-one-call-out scale floor, 7 scam vs 3 genuine): AUC of the call's mean urgency 0.33, of its maximum 0.48; the older hand-made prosody measure 0.38 / 0.52 (genuine calls scored slightly higher than scam calls). Same conclusion as the RAVDESS model: the actors on the recordings do not sound pressured and both speakers share one track. Needs split-channel calls with real caller pressure to be worth using |
| SSL + graph-attention (AASIST-style) voice back-end | `pharos/ssl_gat.py`, `tools/voice_clone.py train_ssl(arch="gat")`, `colab/08_voice_gat.ipynb` | **Built and tested only for plumbing; NOT trained or benchmarked.** A compact re-implementation of the AASIST structure (spectral and temporal graphs, graph-attention layers, graph pooling, heterogeneous attention with a master node, max/mean read-out) on top of XLS-R; it learns a toy task and loads through the same `load_detector` / `SSLDetector` interface (checkpoint kind `xlsr-gat`). It is not the authors' code. Notebook 08 trains it on the same data as notebook 05 and reports it next to the plain XLS-R head; keep it only if it beats that head on the 2021 telephone EER and on the real-call false-alarm rate. The shipped voice detector is unchanged |

### Dense members against the shipped model (1 December)

Window level, "is this part of the call risky?" (risk >= 2), **mean of the five grouped test splits**, speakers separated:

| model | clean: AUC / precision / recall | with recognition errors: AUC / precision / recall |
|---|---|---|
| TF-IDF, rules, retrieval (shipped; run on the laptop) | 0.923 / 0.83 / 0.82 | 0.916 / 0.84 / 0.80 |
| BGE-m3 member alone (run on a Colab T4) | 0.874 / 0.74 / 0.79 | 0.862 / 0.73 / 0.75 |
| e5-small member alone (run on the laptop, same splits as TF-IDF) | 0.794 / 0.67 / 0.70 | 0.785 / 0.68 / 0.68 |

The Colab run and the laptop runs cut the same 475 dialogues into five splits differently (most likely a library-version difference), so compare BGE-m3 with the others by these means only, never split against split.

**Does a combination help? Measured with e5-small** (all members on the laptop's splits; 21,184 windows). Call level, speakers separated, clean text; alert thresholds re-tuned for each row on these same rows, so every row is somewhat optimistic. "ASR-style" calls are written the way speech recognition outputs them.

| system | ASR-style: scam flagged (110) | alert before the victim complied (50) | harmless warned (136) | harmless at SCAM | written: scam flagged (103) | harmless warned (126) | harmless at SCAM |
|---|---|---|---|---|---|---|---|
| TF-IDF alone | 104 | 45 | 23 | **1** | 102 | 23 | **2** |
| e5-small alone | 107 | 46 | 60 | 35 | 101 | 57 | 42 |
| equal-weight average | 107 | 47 | 31 | 6 | 103 | 26 | 4 |
| stacked committee | 105 | 47 | **19** | 3 | 103 | **18** | 3 |
| stack without the spread input | 104 | 46 | 19 | 2 | 103 | 18 | 3 |

And on the saved draft transcripts of the ten real recordings (replayed through the engine): the shipped model alerts on 6/7 scam calls, all 6 as SCAM, and on 0/3 harmless calls. The TF-IDF + e5 committee alerts on 6/7, only 5 as SCAM (`r18` stays at a warning), and **warns on one harmless call** (`r11`).

**Decision: the committee stays off.** The stack warns on fewer harmless calls in the synthetic corpus, but it puts more of them at SCAM (the red alert), and on the real transcripts it is worse. Ten calls is far too few to settle it either way; it is enough not to switch on something new before a demonstration. The stack's weight on e5 for the risk score is 0.09 against 0.70 for TF-IDF.

Plumbing checked the same day: the saved TF-IDF + e5 folder, and a three-member folder with a **random** tiny model standing in for MuRIL, both load in the engine with online learning on, take a "Real scam" answer and roll it back. So a better table from `07` can be switched on without code changes.

This says nothing about a combination that includes BGE-m3 or MuRIL. That needs the combined table from `colab/07_advanced_models.ipynb`, where every member shares one set of splits. The 1 December run of `09` did not produce it: the TF-IDF step stopped on a missing `cache/` folder, the notebook carried on regardless, and the last step had nothing to combine. Both faults are fixed: `train_intent.py` creates the folder, and `07`/`09` now stop at a failed step, copy each finished step to Drive and skip it on a re-run.

### Does learning from the user's answers help? A stream test

`train/simulate_online.py` replays the held-out stories of a grouped fold as a stream of calls, in random order, **test then train**: the outcome of each call is taken with the model as it is at that moment, then the user's answer (optionally wrong) updates it. A base model is trained on 3 folds, the stream is one unseen fold, a further unseen fold measures what was forgotten. Folds 1-4 (fold 0 only chose the hyper-parameters): 380 calls, 203 benign and 177 scam. Shipped fusion parameters.

| variant (answers always correct) | benign calls warned or SCAM | benign reaching SCAM | scam reaching SCAM | scam flagged | window log-loss | retention FPR / TPR (0.146 / 0.813 before) |
|---|---|---|---|---|---|---|
| frozen model | 34/203 (17 %) | 1 | 135/177 (76 %) | 166/177 | 0.3955 | unchanged |
| **retrieval memory grows (what the engine did before)** | **16/203 (8 %)** | 0 | 143/177 (81 %) | 166/177 | 0.3282 | 0.117 / 0.801 |
| weights learn (L2-SP, replay, gate) | 34/203 (17 %) | 2 | 135/177 | 166/177 | 0.3960 | 0.142 / 0.811 |
| weights learn + hashed online n-gram block | 35/203 | 2 | 135/177 | 166/177 | 0.3967 | 0.142 / 0.809 |
| memory + weights | 16/203 (8 %) | 0 | 143/177 | 166/177 | 0.3284 | 0.116 / 0.801 |
| memory + weights + hashed block | 16/203 (8 %) | 0 | 143/177 | 166/177 | 0.3288 | 0.114 / 0.799 |
| memory + weights, no L2-SP pull | 13/203 (6 %) | 0 | 126/177 (71 %) | 163/177 | 0.3506 | 0.081 / 0.733 |
| memory + weights, no safeguards at all | 29/203 (14 %) | 4 | 100/177 (56 %) | 152/177 | 0.5287 | 0.094 / 0.589 |

With **20 % of the answers wrong**: memory 20/203 benign alerted, 137/177 scam to SCAM; memory + weights 19/203, 136/177; no L2-SP pull 20/203, 121/177 (retention TPR 0.709); no safeguards 34/203, **5 benign calls to SCAM, scam to SCAM 78/177 (44 %), retention TPR 0.558**; removing only the replay, only the trust region or only the gate changed nothing measurable (the L2-SP pull dominates; the others are back-stops that never bound in this stream).

What this says, without spin:
* The learning that helps is the **retrieval memory**: benign alerts halve (17 % -> 8 %) and more scams reach SCAM. **Updating the weights adds nothing measurable** on top (the weights move 0.04-0.2 % of their norm in 95 calls under the safe setting; making them move more, by removing the pull, trades false alarms for missed scams and damages what the model knew). A fixed vocabulary was suspected, so an online-only hashed n-gram block (starts at 0, weaker pull) was added: no change.
* **The safeguards are what make wrong answers survivable**: without them 20 % wrong answers destroy the model (scam to SCAM 76 % -> 44 %, recall retention 0.81 -> 0.56). That is the real result of the design (L2-SP pull towards the offline weights, replay of training windows, a trust region, a validation gate on held-out anchor windows, numbered versions with rollback).
* Caveat that inflates the memory's gain: the corpus renders one story several ways (written, ASR-style, translated), and a stream contains several renderings of the same story, so "the same script came back" is common. Real scam scripts do recur, but not this often. The result is an upper bound for the memory and says nothing about new scripts.
* Hyper-parameters (pull 2.0, 12 replayed windows per answer, trust radius 0.5) come from fold 0 only.

So the memory is always on when feedback is on, and weight learning is a switch with its state, versions and rollback (`GET /v1/online`, `POST /v1/online/rollback?to=N`, state in `PHAROS_STATE`). `server.py` leaves it off unless `PHAROS_ONLINE=1`; the Colab demo notebook (`02`) turns it on (`ONLINE_LEARNING = True`) so that the weights do change from the answers during use, inside the safeguards above, which at the default settings neither helped nor hurt on this stream.

**The offline half: `train/retrain_from_feedback.py`.** Online updates work over a fixed vocabulary, so a word that only appears in a new scam script can never get a weight. This script refits the whole TF-IDF model (vocabulary, retrieval base, heads) on the corpus plus the stored, digit-scrubbed feedback windows, runs grouped cross-validation with and without those windows on the same folds, and replaces the model only if benign alerts and caught scams are no worse than a 1 % allowance, and not worse at all when the candidate answers the stored feedback no better than the current model (the previous file is kept as `.bak-<time>`). First run on real data (13 windows from a two-call server test, 3 folds): feedback already answered correctly before and after (100 %), 842 versus 846 of 876 scam call-views flagged, 183 versus 178 of 1,048 benign warned; under the rule above that is rejected. Tactics a confirmed scam did not vouch for are filled by the current model's prediction (self-training). Its gate can reject harm; it cannot prove a gain, because a feedback window may resemble a corpus dialogue. It refits the TF-IDF member only; the transformer and dense members are retrained with notebook 07.

### Two platform bugs found on the way (CPU only; a GPU is not affected)
With torch 2.4.0+cpu on the development PC, PyTorch's fused attention returned NaN for a padded batch whenever several threads were used (reproduced with MuRIL), and WavLM returned NaN or crashed with more than one thread. The code forces eager attention on CPU and runs WavLM on one thread there.

## ASR bake-off (T4 GPU, speech passed through AMR-NB, FLEURS test; WER % / seconds per 5 s chunk)

| model | Hindi | Punjabi | English | latency |
|---|---|---|---|---|
| Whisper small | 72 | 100 | 20 | 0.1-0.35 s |
| Whisper large-v3 | 30 | 80 | 10 | 0.4-1.4 s |
| **IndicConformer 600M** | **11** | **26** | - | **0.04 s** |

Whisper writes phone Hindi/Punjabi in Urdu script about as often as in Devanagari/Gurmukhi; that text is discarded and the Indic stream is used.
On a laptop CPU Whisper-small needs about 5 s per 5 s chunk (it always encodes a padded 30 s window), so real time needs the GPU server.

## Voice-clone detector (T4, 2019 dev, 2021 LA eval = unseen attacks on real telephony codecs, FLEURS real speech, MMS-TTS and Bark fakes)

> **These numbers belong to the October 2026 weights, which are no longer available** (they were never stored in git). Weights retrained with `colab/09_train_all.ipynb` follow the same recipe and data, with the ASVspoof 2019 train and dev splits read from a Hugging Face mirror, but they are different weights: do not quote the tables below for them. `09` calibrates on FLEURS test speech through a simulated phone codec (it has no real call recordings and does not run the 2021 evaluation).

**Retrained weights from `09` (checked 2026-12-01).** Both files load strictly into the engine. Values stored in the checkpoints: XLS-R best dev EER **0.35 %** at step 2500 (dev threshold 7.44); phone CNN dev EER **23.4 %** (threshold 0.31). The dev clips are ASVspoof 2019 dev through the simulated phone codec (the XLS-R figure uses 300 + 300 of them), with **the same kinds of fakes as the training set**, so 0.35 % says nothing about unseen generators. On five Windows text-to-speech clips (a generator neither model trained on) with the XLS-R dev threshold, every chunk scored p(synthetic) = 1.00; their raw scores (-15 to 1.2) are also far below the calibrated threshold; the CNN mostly missed them (0.01 to 0.71). All five clips are synthetic, so this says nothing about **false alarms on real callers**: no live human caller has been tested.

**Calibration from the executed `09` (FLEURS test speech in English/Hindi/Punjabi and MMS-TTS speech of 180 of those sentences, both through the simulated phone codec):**

| | threshold | real clips called synthetic | MMS-TTS fakes caught |
|---|---|---|---|
| XLS-R | **7.11** | 1.3 % of 226 | 96.1 % of 180 |
| phone CNN | its own (0.31) | 1.3 % of 227 | 94.4 % of 180 |

How to read it: MMS-TTS is **a training generator** (unseen sentences), so "fakes caught" is the easy case. The XLS-R threshold is the lower of its dev threshold and the 1st percentile of these same real clips, so its 1.3 % is **low by construction**; the CNN's threshold was not chosen on them. During training the XLS-R dev EER was 2.11, 0.88, 1.76, 0.88, **0.35 (kept)**, 0.88, 0.88, 0.88 % at steps 500 to 4000 while the matching dev threshold jumped between -9.96 and 9.59, which is why the threshold is calibrated separately. On the laptop CPU, XLS-R takes about 3.5 to 6 s per 10 s chunk (use the GPU server for live calls). A high voice score cannot raise an alert by itself (`voice_warn` is off); it adds at most 0.15 to a call that already sounds suspicious.

| | old Model 2A | phone-trained CNN | fine-tuned XLS-R 300M |
|---|---|---|---|
| ASVspoof 2019 dev, clean / through phone codec, EER % | 0.0 / 38.4 | 5.0 / 20.1 | 0.0 / 0.0 |
| ASVspoof 2021 LA eval (unseen attacks, real codecs), EER % | 34.1 | 34.2 | **12.0** (per codec 5.9 opus ... 17.6 pstn) |
| real FLEURS speech wrongly flagged fake (en / hi / pa, clean) | **100 / 98 / 90 %** | 0 / 0 / 0 % | 3 / 14 / 1 % |
| ... through a phone codec | 42 / 56 / 30 % | 6 / 13 / 2 % | **23 / 22 / 3 %** |
| fakes caught: MMS-TTS (its training generator) en / hi / pa | 14 / 77 / 0 % | 98 / 99 / 100 % | 100 / 100 / 100 % |
| fakes caught: Bark (a generator it never saw) en / hi, clean | 47 / 37 % | **2** / 83 % | **93** / 98 % |
| **the team's 10 real call recordings, 5 s chunks flagged fake** | not run | 1 % of 152 | **89 % of 135 at the default threshold** |

Reading: the old model (0.00 % EER on clean dev) called almost all real Indian-language speech fake. The phone CNN fixes that and stays quiet on the real recordings, but does **not**
generalise to unseen fake generators (2021 EER 34 %, Bark English missed). The XLS-R fine-tune (`05_voice_ssl.ipynb`) is far better on every unseen-fake benchmark, **but its
default threshold (10.88, set where the dev EER was 0 %) calls 89 % of the real call chunks fake**: real narrowband phone speech scores 7-10 (5th/50th/95th percentile 1.3 / 9.1 / 11.4),
below the clean dev and ASVspoof speech it was tuned on (ASVspoof 2021 telephone bona fide: 9.7 / 13.7 / 14.8). `06_voice_calibrate.ipynb` scored every evaluation set once; choosing the threshold
on the real calls instead of the benchmark gives this operating table (score below the threshold = flagged fake):

| threshold | real call chunks flagged | ASVspoof 2021 bona fide (telephone codecs) | 2021 spoof caught | MMS-TTS caught (coded) en / hi / pa | Bark caught (coded) en / hi |
|---|---|---|---|---|---|
| 10.88 (default) | **89 %** | 9 % | 84 % | 100 / 100 / 100 % | 88 / 98 % |
| 4 | 8 % | 1 % | 60 % | 86 / 86 / 96 % | 10 / 97 % |
| **1.3 (chosen)** | **5 %** | 1 % | 55 % | 83 / 74 / 87 % | **5** / 93 % |

At 1.3 no real call's smoothed voice score exceeds 0.30 (the engine boosts a call only above 0.5 and says "AI-generated" only above 0.8), so the real recordings never trigger it;
a synthetic voice that scores low on most chunks needs about 4-5 chunks (20-25 s) to cross 0.8. The price: English Bark fakes score 3-11, inside the range of real calls, and are no longer separable.
Deployment: the GPU demo server uses the XLS-R detector at 1.3 when `voice_ssl.pth` is in Drive (`PHAROS_VOICE_THR`), the laptop CPU engine keeps the phone CNN (XLS-R needs a GPU).
In every case the voice signal only boosts a call the text already finds suspicious; it never raises an alert alone. A fine-tune that also sees real call audio as human would be the next step
(real calls would have to be paired with fakes that also went through a real handset, or the model learns the channel instead of the fake).

## Run

```
cd pharos-engine
python data-v2/build.py                          # dialogues.jsonl (232) + validation;  --review writes the native-speaker sheet
python train/train_intent.py --no-mirrors --extra data-v2/asr_roundtrip.jsonl      # grouped-CV by story family; --save models/x.joblib
python -m pharos.replay --eval --model models/intent_nomirrors_asr.joblib --cache cache/asr_small_5s.json   # the 10 real recordings (CPU ASR)
PHAROS_TOKEN=secret uvicorn server:app --host 0.0.0.0 --port 8765     # the app posts chunks here (see the app README)
```

GPU / Colab (upload `pharos-engine.zip` from `python tools/make_bundle.py --with-model [--recordings]`): `colab/01_asr_bakeoff.ipynb`,
`02_engine_server.ipynb` (GPU engine behind an https tunnel + replay of the real recordings), `03_voice_clone.ipynb`, `04_tts_roundtrip.ipynb`,
`05_voice_ssl.ipynb`, `06_voice_calibrate.ipynb` (raw scores to pick the XLS-R threshold). Self-checks: `python -m pharos.text|fusion|asr|acoustic|feedback|prosody`, `python tools/voice_clone.py`, `python tools/telephony_channel.py --selftest`.

## Results so far (read the caveats)

* **Held-out story families** (5-fold, 144 families; the model never saw the family; no copies of the real recordings in training; 475 dialogues = 229 written
  (en 86, hinglish 45, hi 43, pa 44, punglish 14, minus 3 copies of the real calls) + 246 ASR-style copies):
  written text 102/103 scam dialogues flagged, alert before the victim complies 46/47, benign wrongly *scam* 0-2/126, wrongly *warn* about 23/126 (18%);
  **ASR-style text** (speech -> phone codec -> the engine's ASR, English/Hindi/Punjabi) 104/110 flagged, 45/50 before compliance, benign *scam* 1-2/136, *warn* about 23-25/136 (17-18%).
  By language (all text, split view; benign warn / scam flagged): English 15/94 / 72/72, Hindi 17/69 / 59/60, Hinglish 2/25 / 20/20, **Punjabi 9/68 / 47/53**, Punglish 3/6 / 8/8.
  Punjabi benign warns fell from 12/25 to 9/68 after adding 15 legitimate Punjabi look-alike calls (batch 13); missed when held out: Punjabi investment-task, OLX-QR, sextortion and
  bijli-AnyDesk stories. The fusion parameters are now chosen at the middle of a good region (cost averaged with one-step neighbours), not at the single cheapest cell; the same set won.
  Caveat: synthetic text by one author, fusion parameters tuned on the same out-of-fold predictions, results move a little run to run.
* **Real role-played recordings on the GPU engine** (Whisper large-v3 + IndicConformer, T4, 5 s chunks, median 0.9-1.0 s processing per chunk), scored with the
  no-copies model `intent_nomirrors_asr.joblib` (so nothing here was seen in training; `Recordings/events.csv` first-risk times are my reading of draft transcripts):

  | call | first risky ask | warn at | scam at | note |
  |---|---|---|---|---|
  | r04 (link + "small payment") | 49.6 s | 30 s | 55 s | |
  | r06 (address + "small verification payment") | 26.5 s | 30 s | 35 s | |
  | r08 (bank "verify immediately", verification code) | 12.1 s | 10 s | 25 s | |
  | r10 (Hindi/Punjabi/English) | - | 20 s | 45 s | Indic stream |
  | r13 (job offer, 1500 rupee fee) | 42 s | 5 s | 45 s | recruiter + work-from-home opener already looks like a known scam |
  | r15 (bank "unusual activity", code ask) | 16.5 s | 15 s | **never (warn only)** | score peaks at 0.897, just under the 0.9 SCAM threshold; with the earlier model it reached SCAM at 35 s |
  | r18 (Flipkart refund, victim complies) | 60.6 s | 30 s | 45 s | card number read at 73 s: **alert 28 s earlier** |
  | r11 / r12 / r17 (non-scam) | - | - | - | stay *safe* |

  7/7 scam calls alerted (6 as SCAM, `r15` as WARN), 3/3 non-scam safe. The alert reaches the user about 1 s after the deciding chunk. The delay behind the first risky ask is 3-19 s: the model waits for a second tactic
  before saying SCAM. Only r18 contains a real compromise, so "alert before the victim complies" is shown on one real call plus the synthetic dialogues.
  The shipping model (`intent.joblib`, which has seen near-copies of r04/r06/r08/r15, so not independent) gives SCAM on all seven (r15 at 30 s).
* **Phone end-to-end (Galaxy M33, privileged app, USB link to the laptop engine, laptop-CPU ASR, 2026-10-09; run twice):** `r18` played from the phone's speaker and captured by its microphone
  (so noisier than a cellular capture) and POSTed chunk by chunk. Run 1 (earlier shipping model): *warn* after the 4th chunk (20 s of audio), *scam* after the 9th (45 s), 28 s before the card number.
  Run 2 (the retrained shipping model, through the app's own Start/Stop buttons): *warn* only (score 0.90-0.93, never three tactics heard through the noisy mic path), so a SCAM through this
  mic path is not guaranteed. On screen: the Save & test connection button reported "Engine ready: small on cpu + voice check + learning", the dashboard showed the SUSPICIOUS card with its
  reason, the Engine card (online, 4.6 s round trip, last words heard) and the Real scam / False alarm buttons; the heads-up notification and an ALARM vibration fired; the call end reached the server.
  Pressing Real scam sent `/v1/feedback`, but I pressed it before the call's queued chunks had finished, so the server could not credit it yet ("not recorded" in the app log). Fixed on the server:
  early feedback is held and credited when the call ends, and a call is credited only once.
* **Phone -> hosted GPU engine (Galaxy M33 -> Cloudflare tunnel -> Colab T4 with large-v3 + Indic, 2026-10-09):** the app's Save & test connection reported "Engine ready: large-v3 on cuda + Indic"; `r18` played from the phone speaker and captured by its microphone gave *warn* 37 s and *scam* 47 s after capture start (26 s before the card number), the alert text carrying "based on: ..."; the engine card showed round trips of 1.4-2.7 s from the phone (1.4-1.5 s from the laptop on the same network).
* **Re-check with the retrained models (2026-12-01).** The call audio was no longer available, so two checks used what was left.
  (1) *Transcript replay*: the ten saved draft transcripts (Whisper-small, from the original audio) fed through the engine in 5 s steps, speech recognition replaced by the text. Both the evaluation and the demo model: **6/7 scam calls alerted, all 6 as SCAM; 0/3 non-scam alerted.** The miss is `r10` (Hindi/Punjabi), whose draft transcript is known to be wrong. This tests the text and fusion stages only.
  (2) *Phone end to end* (Galaxy M33, privileged app, USB link to the laptop engine, Whisper-small on CPU, 10 s chunks, about 3.6 s of recognition each): `r18` and `r11` **re-voiced** from their transcripts with one Windows text-to-speech voice, played by the phone's speaker at media volume 5/15 and captured by its microphone. `r18`: *warn* about 38 s after playback started, *scam* about 59 s, before the debit-card request at 61 s and about 14 s before the card number is read at 73 s; the notification carried "mentions: Flipkart (organisation)". `r11`: stayed *safe* (score peaked at 0.62 with no tactic detected). Synthetic speech is easier to recognise than a telephone call, so these times are not comparable with the earlier real-audio runs and say nothing about the voice check, which was off.
* **Does one "It was a scam" answer fix a miss? Not by itself (2026-12-01).** Four deliberately subtle scam scripts, text only, the server's model with the retrieval memory and online weight learning on. One already reached SCAM. The other three reached only *warn*; after being reported as scams, replaying the same words gave 0.58 -> 0.72, 0.88 -> 0.89 and 0.66 -> 0.69, with **no level change**. Re-worded versions did not change level either (one stayed *safe*, 0.32 -> 0.36). Three ordinary calls stayed *safe* before and after. Four scripts are far too few for a rate, but enough not to promise that a miss is caught next time.
* **A23 -> M33 cellular call: not yet verified (2026-12-01).** Two dial attempts from the A23 over USB and one wait for a hand-dialled call did not reach the M33 (nothing in its call log), so automatic call detection and in-call capture with this build are still to be tested.
* **How robust is the final verdict to ASR noise?** The 10 real recordings replayed with their GPU transcripts corrupted (dropped, mangled, split words; 10 seeds each; evaluation model):
  at 8 % corruption the 7 scam calls end as SCAM 61/70 times (`r15` 7/10, `r18` 7/10 with 1 never warned), at 15 % 52/70 (`r15` only 2/10, mostly WARN), at 25 % 35/70. The 3 non-scam calls never reach SCAM at any
  level (at most 3 WARNs in 10 for `r11` at 15 %). The soft scams (`r15` bank code ask, `r18` Flipkart refund) are the first to drop from SCAM to WARN. A sustained-suspicion route to SCAM
  (score >= 0.8 for 3-4 chunks) was tried in cross-validation and never chosen, so it was removed.
* **Time-to-alert by chunk length, through the real network** (`tools/remote_replay.py`: the 10 recordings replayed chunk by chunk against the Colab T4 engine over the Cloudflare tunnel, one request at a time like the phone; seconds of wall time until the user would see SCAM, shipping model so r04/r06/r08/r15 are not independent; alerts in every case for the 7 scam calls and silence for the 3 benign ones):

| chunks | r04 | r06 | r08 | r10 | r13 | r15 | r18 | mean | round trip median / p95 | chunks sent |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 s | 52.1 | 52.3 | 32.2 | 52.2 | 51.9 | 31.9 | 52.4 | **46.4** | 2.05 / 2.56 s | 83 |
| 5 s | 46.7 | 36.5 | 26.6 | 36.6 | 46.4 | 31.5 | 46.5 | **38.7** | 1.52 / 1.82 s | 159 |
| 3 s | 46.5 | 34.4 | 22.4 | 40.3 | 43.3 | 22.5 | 52.4 | **37.4** | 1.40 / 1.63 s | 262 |
| 3 s + 1 s overlap | 48.4 | 28.4 | 18.5 | 36.4 | 44.4 | 22.3 | 46.4 | **35.0** | 1.37 / 1.55 s | 386 |
| 2 s + 1 s overlap | 65.4 | 32.3 | 20.3 | 42.7 | 8.8 | 23.3 | 54.5 | **35.3** | 1.33 / 1.51 s | 767 |

  Round-trip time is about 1.4-1.5 s per chunk (0.9-1.0 s server, 0.4-0.5 s network + upload) and stays flat as chunks get shorter, so shorter chunks win until the evidence, not the audio, is the limit (`r04` and `r18`, soft cues, do not improve). 2 s chunks with 1 s overlap send a chunk every second but need 1.3 s to answer each, so the queue grows (wall times balloon, `r04` 65 s) and a 2 s greeting made Whisper hallucinate "this is a video of me talking to a friend", which pushed `r13` to SCAM at 6 s, 36 s before its first risky ask (none of the 3 s or longer settings produced a hallucination): not usable. 3 s + 1 s overlap (a chunk every 2 s, answered in 1.4 s) is the fastest stable setting. The app default is now 3 s with 1 s overlap (Preferences still offers 3 / 5 / 10 s and the overlap switch).
* **Confidence intervals (Wilson 95 %) for the headline numbers:** written text, scam flagged 102/103 = 99.0 % (94.7-99.8); ASR-style text, scam flagged 104/110 = 94.5 % (88.6-97.5), alert before compliance 45/50 = 90 % (78.6-95.7); benign warned 23/136 = 16.9 % (11.5-24.1), benign reaching SCAM 1/136 = 0.7 % (0.1-4.0); real calls: 7/7 scam alerted (64.6-100), 3/3 benign safe (43.8-100). Ten real calls cannot narrow those last two.
* **Ablations (grouped cross-validation by story, same data; split view, ASR-style text; scam flagged of 110 / alert before compliance of 50 / benign warned of 136):** full system 104 / 45 / 23.
  No keyword (L1) features: 104 / 46 / **29** (more false warns). No L2 retrieval features: 104 / 45 / 22 (no measurable change; L2 is kept for the explanation and the feedback loop). No corrupted training copies: **102** / **43** / 23.
  ASR-style dialogues not trained on: **97** / **41** / 18 (less sensitive: fewer false warns, 7 more scams missed). Fusion parts removed one at a time change little in this synthetic test; **the rolling fusion as a whole** cuts false SCAMs from 4-5 to 1 per 136 benign calls and false warnings by 3-5 compared with letting every window decide (`train/ablate.py`).
* **No-learning baseline (keyword rules only, same cross-validation windows):** 75/103 scam calls flagged on written text and **55/110 on ASR-style text** (the rules miss translations and ASR errors), against 102/103 and 104/110 for the trained system, with more false warnings (30-40 of 126-136).
* **A learned fusion (gradient boosting over the rolling features) was trained and compared** (`train/train_fusion.py`): it lost on the weighted cost (541 versus 473) and the hand-tuned fusion stays.
* Latency: NLP + fusion about 20-40 ms; prosody about 12 ms; the GPU server makes ASR about 0.9 s per chunk, so time-to-alert is about chunk length + 1 s.
  On a laptop CPU Whisper-small needs about 4-5 s per 5 s chunk, so real time needs the GPU server.

## Known gaps (honest list)

* **Voice-clone detector**: the phone CNN is quiet on real calls but misses unseen fakes; the XLS-R fine-tune (threshold 1.3, chosen on the real calls) flags 5 % of real chunks and catches about 55 % of 2021 spoofs and 74-93 % of TTS/Bark fakes, but misses English Bark fakes that look like real calls. It is a weak signal, validated on benchmark fakes only: no fake voice has ever been heard over a real call.
* **Acoustic urgency** is unvalidated. On the 10 mixed-channel role-played calls its value drifts 0.0-0.6 and a benign call (r11) reaches 0.43 while two scam calls (r08, r15) stay near 0.1,
  because actors do not sound pressured and both speakers share one track. It therefore only explains alerts. It needs split-channel calls with real caller pressure to be worth using.
* **Diarization of mixed audio** (VoIP) is a weak hand-made labeller (74 % of speech time on one real call) and is not wired into the engine; cellular calls do not need it. A neural speaker embedding (WavLM-SV) was tried in v2.2 and was not the fix on narrowband phone speech (0.565 online / 0.757 after the whole call against 0.704 for the hand-made labeller, one call; see v2.2 above). **ASR is micro-batched** (3-10 s chunks), not token-streaming.
* Hindi/Punjabi text in the dataset is AI-written and unreviewed by a native speaker (no reviewer available); the 15 + 8 benign look-alikes of batch 13 have no TTS/ASR round trip yet (`04_tts_roundtrip.ipynb` now processes only the new ones).
* Only 10 real calls (all English-led, mixed channel, 7 scam, one compromise) and no live-call test of the engine hook (cellular calls were tested for capture only); incoming-call and VoIP paths untested.
* About a fifth of benign calls (mostly look-alikes: a real bank alert, a relative asking for money, a delivery OTP) still get a mild *warn*; a few legitimate bank calls reach *scam*.
* Fusion thresholds were tuned on out-of-fold predictions of synthetic text; they need a bigger independent evaluation set. The feedback bandit is only simulated until it has seen real feedback.
* Whisper-small/CPU is not real time; hosting is a Colab T4 behind a tunnel (the URL changes each run).
