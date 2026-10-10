* **Single Model (End-to-End Audio LLMs like Flamingo/Qwen2-Audio):** Excellent for code-switching natively, but highly compute-intensive and difficult to deploy for real-time mobile/edge environments. They also suffer from a "black box" problem where it is hard to know *why* a call was flagged.
* **RL-based System:** Reinforcement Learning is overkill for raw detection. It is better suited for taking actions (e.g., deciding *when* to drop a call), but training it requires a massive simulated environment of live scams, which is extremely difficult to curate.
* **Multi-Agent Architecture:** Having multiple LLM agents converse to decide if a call is a scam introduces massive latency. Agents are for complex reasoning, not real-time streaming classification.
* **Multi-Model Architecture + RAG (The Winner):** Recent 2024 and 2025 research on voice phishing proves that parallel multimodal architectures—where audio and text are processed simultaneously—yield the highest accuracy and lowest latency. Combining this with a RAG (Retrieval-Augmented Generation) system for dynamic script matching provides the ultimate defense.

---

## The Core Architecture: Dual-Stream Multimodal Fusion

Instead of waiting for transcription, the system will split incoming call audio into rolling 500-millisecond to 1-second chunks. These chunks are fed into two parallel processing streams simultaneously.

### Phase 1: Real-Time Ingestion Layer

You cannot process whole sentences.

1. **Audio Buffer:** Captures raw audio via WebSockets or telecom APIs.
2. **VAD (Voice Activity Detection):** Use a highly optimized tool like Silero VAD to drop silence immediately. If no one is speaking, no compute is wasted.
3. **Chunking:** Audio is sliced into overlapping 1-second frames and pushed to the two main streams.

### Phase 2: Stream A — Acoustic Forensics (The Voice Engine)

*This stream runs on the raw audio and does not care about what is being said.*

1. **Streaming Diarization:** Using **Pyannote.audio** (as your mentor suggested). Instead of diarizing the whole call, Pyannote assigns a rolling speaker embedding to track if "Speaker A" suddenly changes voice profiles (a common tactic in deepfake hand-offs).
2. **Voice Cloning & Synthetic Detection:** You extract LFCC/MFCC features or use **Resemblyzer** to look for biological anomalies. AI-generated voices (like ElevenLabs clones) often lack natural micro-tremors and have algorithmic breathing patterns.
3. **Acoustic Urgency:** A lightweight classifier determines if the speaker's pitch and speech rate indicate artificial urgency or aggression.

### Phase 3: Stream B — Semantic & Intent (The Text Engine)

*This stream handles the actual linguistic content and code-switching.*

1. **Code-Switched Streaming STT:** Standard Whisper is too slow for real-time streaming, and standard STTs fail at Hindi/English code-switching mid-sentence. **Nvidia NeMo FastConformer** or a heavily quantized, fine-tuned streaming ASR model is required here to accurately capture Hinglish/Punglish on the fly.
2. **RAG-Powered Threat Matrix:** Instead of training a model on every new scam, you maintain a Vector Database of known scam scripts, trigger phrases, and social engineering templates (e.g., "FedEx customs," "TRAI disconnect," "OTP verification"). The transcribed text is embedded in real-time and queried against this database. If a new scam emerges tomorrow, you just add the transcript to the database—no model retraining required.
3. **Intent Classifier:** A lightweight, multilingual NLP model (like a fine-tuned IndicBERT or KoBERT equivalent for Indic languages) checks the transcription for psychological manipulation (e.g., coercion, financial demands, isolation tactics).

### Phase 4: The Fusion & Decision Engine

Both streams output real-time vectors (a set of scores) every second.

1. **Time-Series Fusion Model:** A fast machine learning model (like XGBoost or a lightweight BiLSTM) takes the Acoustic scores (Deepfake Probability, Urgency) and Semantic scores (RAG Similarity, Intent) and combines them.
2. **Decay Function & Thresholds:** A single suspicious word shouldn't cut the call. The fusion engine keeps a rolling "Threat Score" over the last 15 seconds. If the score breaches the threshold, a real-time WebSocket alert is fired to the user interface.

---

## Why This Architecture Wins

1. **Ultra-Low Latency:** Because the Acoustic stream doesn't wait for the text, and the STT is streaming, you can trigger an alert within 1 to 1.5 seconds of a fraudulent phrase or synthetic glitch occurring.
2. **Zero-Day Scam Protection (via RAG):** The RAG implementation means you don't have to constantly retrain your NLP model. When scammers switch from "FedEx" to "Customs Department," you just update the RAG database.
3. **Bypasses Text Vulnerabilities:** If the scammer is a deepfake bot, the STT might just read normal text ("Hello, this is your bank"). A text-only NLP model would mark it safe. The Acoustic stream will catch the synthetic nature of the audio and flag it anyway.
4. **Mentor Alignment:** It natively incorporates the benchmarks, Pyannote, and Resemblyzer effectively while keeping open-source frameworks at the core.
