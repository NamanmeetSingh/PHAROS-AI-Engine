# Changelog: what changed and why

Numbers and caveats for everything below are in [`pharos-engine/ENGINE.md`](pharos-engine/ENGINE.md).

## December 2026: demo readiness

| Change | Why |
|---|---|
| v2.2 (below) is now in the repository | It was built on 13-15 October and never pushed, and the local folder was later gone. It was rebuilt from the recorded file edits of that work, checking each file against the snapshot stored before every edit, then re-tested |
| `train/retrain_from_feedback.py` (new) | Online updates can only move weights over a fixed vocabulary, so a word that is new in a scam script can never be learned there. This refits vocabulary, retrieval base and heads from the stored feedback, and promotes the result only if grouped cross-validation says it is no worse |
| Demo notebook `02`: mounts Google Drive itself, and says loudly when the voice check is off | The voice weights live on Drive; forgetting to mount it silently ran the demo without the AI-voice signal |
| Demo notebook `02`: `ONLINE_LEARNING = True` | So the weights really change from the **Real scam / False alarm** answers during use. `server.py` itself still defaults to off |
| Demo notebook `02`: new cell showing weight version and drift | To show, during a demo, what the engine learned from an answer, and how to roll it back |
| `colab/09_train_all.ipynb` (new) and a parquet reader in `tools/voice_clone.py` | The voice weights were never in git and are lost. Notebooks `03`/`05` need ASVspoof archives on Drive; `09` needs none: it reads the Hugging Face mirror on the Colab runtime, trains CNN, then XLS-R, calibrates the XLS-R threshold on unseen speech, then trains the intent committee |
| Demo notebook `02`: picks the voice model and threshold from `voice_calibration.json` | The old hand-set threshold (1.3) belonged to the old weights. An uncalibrated XLS-R is only used when there is no CNN, with a warning |
| Demo notebook `02`: the committee is used only with `USE_ENSEMBLE = True` | It used to switch on whenever a trained committee was on Drive, even one that scored worse |
| Alerts: `mentions: ...` keeps its place among the six evidence lines | When many keyword hits arrived, the line naming the app or organisation was cut off |
| Top-level `README.md` and this changelog (new) | The repository had no entry point |
| Voice weights retrained with `09` (CNN and fine-tuned XLS-R) and calibrated | Replaces the lost weights. The XLS-R threshold is set on unseen real speech through a simulated phone channel; caveats in `ENGINE.md` |
| `train/train_intent.py --dump-oof` creates its folder; notebooks `07`/`09` stop at a failed step, copy each finished step to Drive and resume | In the first run of `09` the TF-IDF step stopped on a missing `cache/` folder, `\| tail` hid the failure, the notebook ran on, and it ended with no combined table and no saved text models |
| BGE-m3 and e5-small measured; the committee stays off | Alone, both score below the shipped model (five-split mean AUC 0.874 and 0.794 against 0.923). TF-IDF + e5 stacked warned on fewer harmless corpus calls but put more of them at SCAM, and on the ten real transcripts added one false warning. No combined table with BGE-m3 or MuRIL exists yet |

## v2.2 (October 2026): the advanced models of the original design, added beside the shipped ones

**Why.** The first design named MuRIL / XLM-R, dense multilingual retrieval, entity extraction, neural speaker embeddings, eGeMAPS urgency and a graph-attention voice back-end. The working engine had replaced several of them with lighter substitutes, and its model weights never changed after training. v2.2 adds the planned parts **without removing the substitutes**, and measures each one. Each is switched on by a file or an environment variable.

| Added | Why | What the measurement said | In the live path? |
|---|---|---|---|
| CRF + fuzzy gazetteer entity tagger (`pharos/entities.py`) | Alerts should name what was mentioned (app, organisation, amount, document) | F1 0.646 on the 281 annotated entities, against 0.344 for the name list alone | Yes, as evidence text, when `models/ner.joblib` exists |
| Online weight learning (`pharos/online.py`) | Weights should change from the user's answers | Safe, but no measurable gain over the retrieval memory alone. Without its safeguards, 20 % wrong answers cut scams reaching SCAM from 76 % to 44 % | Demo notebook: on. Server default: off |
| MuRIL / XLM-R multi-task classifier (`pharos/transformer_intent.py`) | Native-script Hindi and Punjabi, meaning beyond n-grams | Not measured in October (needs a GPU). 1 December: fine-tuned on a T4, no like-for-like comparison yet | No |
| Dense retrieval, linear probe, zero-shot tactic prototypes (`pharos/dense.py`, `prototypes.py`) | Similarity by meaning, and a signal that needs no labels | Not measured in October. 1 December: BGE-m3 and e5-small alone are below the shipped model | No |
| Stacked committee with disagreement as uncertainty (`pharos/ensemble.py`) | Use all members instead of picking one | Pipeline verified; a deliberately weak stand-in member did not improve it. Enable only if notebook `07`'s table beats TF-IDF | No (`PHAROS_ENSEMBLE`) |
| WavLM speaker tracking (`pharos/speaker.py`) | Speaker separation and voice-handoff detection on mixed audio | 0.757 after the whole call, 0.565 online, against 0.704 for the existing labeller; handoff detection unreliable | No |
| eGeMAPS urgency (`pharos/egemaps.py`) | Standard acoustic feature set for pressure in the voice | Did not separate 7 scam from 3 genuine calls (AUC 0.33-0.48) | No |
| XLS-R + graph-attention voice back-end (`pharos/ssl_gat.py`) | The AASIST branch of the design | **Not trained or benchmarked** (notebook `08`) | No |
