## Track B — Prototype → Production Roadmap

### 0. What this validation run actually proved (and didn't)

The executed notebook confirms: every module *runs end-to-end* — ASR, transliteration, keyword cascade, RAG
search, MuRIL/XLM-R fine-tuning, NER, fusion, SHAP, export. That's a real result — the architecture is wired
correctly. What it does **not** prove is that any component works well, because every dataset in this run was
either tiny-and-templated or purely synthetic. The empty NER output and thin SHAP explanation were both
downstream of that, not architecture bugs (see diagnosis above). Treat this run as "plumbing verified,"
not "performance verified."

---

### 1. Data — the actual bottleneck (do this first, before more modeling)

Nothing below matters until this exists in some form:

- **Real call data.** Partner with a telecom operator, bank fraud team, or cybercrime cell for anonymized
  recordings/transcripts of real vishing attempts (many jurisdictions' telecom regulators or CERT-In-adjacent
  bodies publish or share sanitized scam-call corpora for research — worth directly inquiring). Failing that,
  budget for professionally scripted/acted calls across all three languages and code-switch patterns, recorded
  by people who aren't the same people writing your test set (avoids the "templates as their own validation
  set" trap this run fell into).
- **Labeling protocol, not ad hoc labels.** Define label guidelines for each of the three intent classes with
  edge-case examples (e.g., a real bank calling about KYC vs. a scammer impersonating one — these can sound
  nearly identical acoustically and lexically; the label boundary needs to be explicit and human-agreed, not
  inferred by whoever's annotating that day).
- **NER data at real scale.** 40 duplicated rows will never train a usable entity extractor. Budget for
  hundreds to low-thousands of BIO-tagged utterances, ideally weak-labeled first (regex/dictionary tag known
  entities) then human-corrected, which is far cheaper than tagging from scratch.
- **A frozen, held-out test set from day one.** Carve this out before any tuning starts, from a different
  data source/time period than training data if possible, so later performance claims are trustworthy.

### 2. Module-by-module hardening

| Module | Prototype state | Production requirement |
|---|---|---|
| ASR | Whisper-small, CPU, no real code-switched audio tested | Whisper-medium/large-v3 or AI4Bharat IndicConformer on GPU; benchmark WER on real recorded code-switched calls (§1d fix above), not gTTS |
| Transliteration | Works, unvalidated at scale | Spot-check normalization quality across dialectal variation in Punjabi/Hindi romanization (people don't romanize consistently) |
| L1 keywords | ~30 seed terms | Needs continuous expansion + a process for who approves new terms and how fast they go live |
| L2 RAG | 10 templates, in-memory, unrealistic threshold | Real Qdrant/Milvus deployment with persistence, hundreds+ of real scam templates, threshold recalibrated on held-out real data, periodic dedup |
| Intent classifier | MuRIL vs XLM-R on 120 templated rows | Retrain both on real labeled data before trusting the comparison — the current 0.87 vs 0.97 gap is very likely a dataset artifact, not a real model quality signal |
| NER | Broken (see diagnosis) | Real dataset (§1), class-weighted loss, proper train/val split, seqeval-based entity-level F1 (not just token accuracy) |
| Fusion | Perfect/trivial synthetic separation | Retrain entirely on real (or realistically-simulated) multimodal call logs once upstream modules produce real scores |

### 3. Infrastructure & serving

- **Streaming pipeline, not notebook cells.** Production needs each module (ASR, L1, L2, intent, NER, fusion)
  as an independently deployable service behind a message queue or streaming framework (e.g. Kafka/Redis
  Streams feeding each stage), so a slow module doesn't block the pipeline and each can scale independently.
- **GPU inference serving.** Batch/serve ASR and transformer models via a dedicated inference server
  (TorchServe, Triton, or a lighter FastAPI+ONNX setup) rather than loading models per-request — this is the
  difference between the 27-second latency you just saw and something workable.
- **Quantization/distillation for latency.** MuRIL, XLM-R, and Whisper are all large enough that hitting a
  <500ms *end-to-end* budget (not just per-module) likely requires int8 quantization or a distilled student
  model for at least the intent classifier, once you have enough labeled data to distill from a larger teacher.
- **Vector store persistence + replication**, not `:memory:` — production needs the scam template store to
  survive restarts and scale horizontally.

### 4. Evaluation & monitoring (ongoing, not one-time)

- **Per-language and per-code-switch-density metrics**, not aggregate accuracy — track WER and intent F1
  separately for pure-Hindi, pure-Punjabi, pure-English, and heavily-mixed segments, since mixed segments are
  exactly where failures concentrate.
- **Calibration monitoring**, not just accuracy — re-run the calibration curve from the acoustic model's
  build periodically; if the fusion model's probabilities drift out of calibration, downstream cost-sensitive
  decisions (warn/escalate) become unreliable even if raw accuracy looks fine.
- **Drift detection on the RAG vector store** — track embedding-space clustering over time; new scam scripts
  should form new clusters, and a human should review before they're auto-trusted as "known" (poisoning risk
  flagged in the architecture review).
- **False-positive cost tracking in production**, not just offline metrics — every real-customer call flagged
  incorrectly has a trust cost; track this as a first-class metric, not an afterthought to recall.

### 5. Governance, privacy, and compliance

- **This is health/financial/PII-adjacent audio data of real people's phone calls.** Before any real call data
  enters this pipeline: define retention limits, encryption at rest/in transit, access controls, and consent/
  notice requirements under applicable law (in India, the Digital Personal Data Protection Act, 2023 and
  telecom-sector regulations both apply — get legal review before ingesting real call audio, not after).
- **Explainability isn't optional here** — if this system triggers real interventions (warnings, call
  termination, escalation), you likely need an audit trail per flagged call: which modality triggered it,
  what the SHAP/attribution output was, and a human-reviewable log, both for debugging and for any regulatory
  or legal scrutiny of false positives affecting real customers.
- **Human-in-the-loop for new scam templates and model updates** — don't auto-deploy retrained models or
  auto-ingest new RAG entries without a review gate, given the poisoning/drift risks already flagged.

### 6. Suggested sequencing

1. Fix the four bugs above and re-run the notebook on GPU with the corrected WER/threshold logic — this gives
   you your first *trustworthy* baseline numbers, even still on synthetic-ish data.
2. Start the data pipeline (§1) in parallel — this is the long pole, so start it now rather than after modeling
   is "done."
3. Once even a few hundred real/realistic labeled examples exist per module, retrain Module 3 and Phase 4 and
   compare against the synthetic-data baseline — expect real numbers to be meaningfully lower; that's the
   honest starting point for production planning, not a failure.
4. Move to service-ized infrastructure (§3) once module-level quality is trusted — don't optimize latency
   before the models are worth serving fast.
5. Governance and monitoring (§4–5) should be designed alongside, not bolted on after — retrofitting audit
   trails and consent flows onto a live system is far more expensive than building them in from the start.
