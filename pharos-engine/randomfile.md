### 1. What is Available in Open Source

You can piece together the foundation of your data from these existing open-source repositories:

* **For Scam Scripts/Transcripts:** There are datasets like the *Scam and Non-Scam Call Conversation Dataset* on Kaggle, which contains hundreds of transcripts based on real-world behavioral tactics and fraud reports. While it is mostly in English, it provides the baseline tactical structures (e.g., banking, tech support).
* **For Code-Switching Context:** There are datasets like the *Code-Mixed Sentences Dataset (Hinglish)* on Kaggle, which contains 25,000 samples of informal Roman-script Hinglish. While this specific set is labeled for cyberbullying (sarcasm, insults, threats), it provides a perfect template for training your models on how Indians actually type and speak when shifting between Hindi and English during coercive or aggressive conversations.
* **For Baseline Human Audio (Safe Calls):** Use *Mozilla Common Voice* (for Hindi and Punjabi) or *MLCommons People's Speech*. This provides thousands of hours of normal, safe human speech to train your system on what a "Bona Fide" call sounds like.

### 2. Why Not GANs? (The Modern Approach to Synthetic Generation)

You asked if you could use GANs (Generative Adversarial Networks) for this. **The answer is no.** GANs (like WaveGAN) are largely obsolete for generating conversational, multi-speaker dialogue because they struggle with long-term linguistic coherence and produce heavy artifacts.

Instead, the modern standard for generating massive, high-quality synthetic datasets relies on a two-step process: **LLMs for Script Generation** and **Neural TTS (Text-to-Speech) for Audio.**

#### Step A: Generating the Transcripts & NER Labels (via LLMs)

You will use an LLM (like GPT-4o, Claude, or Llama 3) to synthetically generate thousands of code-switched transcripts.

1. **Prompting:** You give the LLM a prompt like: *"Generate a 10-turn dialogue between a scammer posing as TRAI and a victim. The scammer must use aggressive Hinglish code-switching. Coerce the user into sharing an OTP."*
2. **Automated NER Tagging:** Instead of manually tagging entities, instruct the LLM to output the data in BIO-format directly (e.g., `["Aapka", "O", "Aadhaar", "B-ID", "card", "I-ID", "suspend", "O"]`).
3. **Data Evolution:** You use the LLM to recursively mutate the scenarios—changing the scam from FedEx to CBI, or changing the tone from urgent to overly helpful. This gives you thousands of unique, high-quality scripts in minutes.

#### Step B: Generating the Audio (via Neural TTS)

Once you have the transcripts, you feed them into state-of-the-art conversational TTS engines to generate the `.wav` files.

* **Indic TTS:** Use **Sarvam AI's models** or **AI4Bharat**, which are explicitly trained to handle Hinglish and Punglish native accents seamlessly.
* **Voice Cloning:** Use models like **XTTSv2 (Coqui)** or commercial APIs like **ElevenLabs** to assign a specific "Scammer Voice" and "Victim Voice." You can feed them a 3-second clip of a real Punjabi or Hindi speaker, and the model will act out your synthetic scripts using those voice profiles.

### 3. Your Action Plan for the PHAROS Dataset

If you want a research-grade dataset without spending months manually recording audio, follow this pipeline:

1. **The Seed Data:** Go to YouTube and find channels that post "scam baiting" videos in India. Download 20-30 of these real interactions. Run them through an ASR model to get the baseline transcripts.
2. **The Synthetic Scaling:** Feed those 30 real transcripts into an LLM and tell it to synthetically generate 2,000 variations covering your three target languages and code-switched boundaries.
3. **The Labeling:** Use the LLM to weak-label the intents (Authority Impersonation, Financial Coercion, Isolation) and extract the NER tags (OTP, Bank Name, ID numbers).
4. **The Audio Generation:** Pass the 2,000 scripts through a multi-speaker TTS pipeline (like XTTSv2) to generate the synthetic deepfake audio.
5. **The Telephony Filter:** Finally, pass all generated audio through the `apply_telephony_bandpass` function we built in Track A so the audio sounds like it came through a real phone network, not a pristine recording studio.