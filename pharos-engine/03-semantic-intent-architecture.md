## Track B: The Semantic & Intent Engine

### The Research Bottleneck: The "LID Routing Trap"

In traditional multilingual systems, engineers use a Language Identification (LID) model to detect the language, then route the audio to a specific monolingual STT model (e.g., an English engine or a Hindi engine). This design treats language detection as a preprocessing step, not as an integrated part of transcription.

This is disastrous for Indian telecommunications. Scammers rely on intra-sentential code-switching (e.g., "Aapka account *block* ho gaya hai, *please verify your* OTP"). LID models fail at mid-sentence shifts, causing up to a 50% relative Word Error Rate (WER) degradation when compared to monolingual baselines.

To solve this, Track B must use a unified, end-to-end multilingual streaming architecture.

### Module 1: Streaming Code-Switched ASR (Speech-to-Text)

To bypass the latency of batch models (like Whisper) and the failure of LID routing, we must implement a streaming architecture trained jointly on multiple languages.

* **The Architecture:** We will utilize a **Conformer Transducer (RNN-T)** or **FastConformer** architecture natively trained on Indic languages (such as models from AI4Bharat or heavily quantized NeMo models). These models emit partial word hypotheses continuously via a sliding window, keeping latency under 500ms.
* **Transliteration & Normalization Pipeline:** To ensure the downstream NLP models do not get confused by mixed alphabets (Roman script vs. Devanagari vs. Gurmukhi), all ASR output is dynamically passed through a transliteration normalizer. Similar to recent Hate Speech detection architectures in Hindi-English, mapping all outputs to a unified script representation preserves the semantic structure of the data for the classifiers.

### Module 2: The Dynamic Vector RAG Threat Matrix

Traditional NLP models fail against "Zero-Day" vishing scripts. If you train a model to recognize "FedEx Scams," it will fail when scammers switch to "TRAI Disconnection Scams" tomorrow. Retrieval-Augmented Generation (RAG) solves this by separating the memory from the model.

* **The Database:** Deploy an in-memory vector database like **Qdrant** or **Milvus Lite**. Populate it with text embeddings of known scam phrases, triggers, and social engineering templates.
* **The Multilingual Encoder:** Use a dense encoder like `BGE-m3` or `paraphrase-multilingual-mpnet-base-v2`. These models map semantic intent rather than exact keywords. "OTP de do" and "Share the OTP" will map to the exact same cluster in the vector space, neutralizing the language barrier.
* **Real-Time Retrieval:** Every 2 seconds, the transcribed text chunk $T_t$ is embedded into a vector $E_t$. The system queries the RAG matrix for the closest known scam vector $V_s$ using Cosine Similarity:

$$Similarity(E_t, V_s) = \frac{E_t \cdot V_s}{\Vert{}E_t\Vert{} \Vert{}V_s\Vert{}}$$



If the similarity score breaches an empirical threshold (e.g., $\tau = 0.85$), it triggers a high-confidence semantic alert.
* **Zero-Day Adaptability:** When a new scam emerges in the real world, you simply append the new script string to the vector database. No model retraining is required.

### Module 3: Psychological Intent & Coercion Classifier

Scammers manipulate victims using specific psychological vectors: Authority Impersonation (Police/Bank), Isolation ("Don't tell your family"), and Urgency ("Your account will be deleted in 5 minutes").

* **The Architecture:** We will deploy **XLM-RoBERTa** or **MuRIL** (Multilingual Representations for Indian Languages). These transformer architectures represent the current state-of-the-art for regional language classification, regularly achieving F1-scores above 0.97 on Indian-language phishing datasets.
* **Fine-Tuning (Multi-Label Classification):** The model is fine-tuned on social engineering transcripts to output independent probabilities across three primary intent vectors:
1. $P(Authority\_Impersonation)$
2. $P(Financial\_Coercion)$
3. $P(Isolation\_Tactic)$


* **Named Entity Recognition (NER):** A lightweight Conditional Random Field (CRF) layer sits on top of the transformer to extract high-risk contextual entities (e.g., "AnyDesk", "CBI", "Customs", "OTP", "Aadhaar").

