### Module 1: Streaming Diarization & Identity Tracking

Standard batch diarization relies on Agglomerative Hierarchical Clustering (AHC) over the entire audio file. For real-time processing, AHC is computationally impossible. We must implement **Online Sliding-Window Diarization** using `pyannote.audio`.

**The Researcher Implementation:**

1. **VAD Pre-filtering:** Before pyannote touches the audio, pass it through Silero VAD. If `probability < 0.5`, drop the frame. This saves massive compute on the embedding network.
2. **Rolling Embeddings (x-vectors):** For every 1-second chunk $C_t$, use the pyannote segmentation model to extract the speaker embedding vector $E_t \in \mathbb{R}^{256}$ or $\mathbb{R}^{512}$.
3. **Centroid Tracking & Cosine Similarity:** Instead of full clustering, maintain a dynamic memory bank of speaker centroids $S_{1}, S_{2}, \dots, S_{k}$.
* Compute the cosine similarity of incoming $E_t$ against the centroids.
* If similarity is below a dynamic threshold $\tau$, instantiate a new speaker centroid.


4. **Deepfake Handoff Detection:** Scammers often use soundboards or switch from a human operator to a synthetic clone. Calculate the frame-to-frame distance: $\Delta E = 1 - \frac{E_{t} \cdot E_{t-1}}{\Vert{}E_{t}\Vert{} \Vert{}E_{t-1}\Vert{}}$. A sudden spike in $\Delta E$ mid-sentence triggers a severe anomaly flag.

### Module 2: Synthetic Voice & Deepfake Detection (The Core)

Single models fail in real-world telephony due to channel variation. A robust researcher-grade approach requires a **Heterogeneous Ensemble Front-end** combining handcrafted digital signal processing with Self-Supervised Learning (SSL).

#### Branch 2A: The Biological Flaw Model (LFCC + ResNet-34)

Human vocal tracts introduce natural irregularities (micro-tremors, breathing). Generative models like Tacotron or VITS produce overly smooth spectrograms. We will capture these using Linear Frequency Cepstral Coefficients (LFCC).

* **Why LFCC?** Unlike Mel-Filter Banks (MFB) which mimic human hearing (logarithmic scale), Linear Filter Banks maintain uniform resolution at high frequencies. Synthetic artifacts are most prominent in the high-frequency bands (4kHz - 8kHz).
* **Implementation:** Extract LFCCs (e.g., 60-dimensional, including static, delta, and delta-delta) from the 1-second chunk.
* **Back-end:** Pass this matrix into your **ResNet-34** architecture. Use Additive Margin Softmax (AM-Softmax) loss during training to maximize inter-class variance between genuine and spoofed audio.

#### Branch 2B: The Spectro-Temporal Graph (SSL + AASIST)

To align with the latest ASVspoof benchmarks (e.g., ASVspoof 2021/2024), we must utilize SSL representations.

* **Front-end:** Use a pre-trained **WavLM** or **Wav2Vec2-Large-XLSR** model. These models extract deep contextual phoneme-level representations that are highly robust against RTC telecom degradation (jitter, packet loss, noise suppression).
* **Back-end:** Feed the SSL embeddings into an **AASIST** (Anti-spoofing with Adaptive Softmax and Instance-wise Temperature) classifier. AASIST uses a heterogeneous stacked graph attention network to model temporal and spectral anomalies simultaneously, producing a state-of-the-art Equal Error Rate (EER) on logical access (LA) datasets.

#### Branch 2C: Biometric Consistency (Resemblyzer)

Extract the d-vector embedding using Resemblyzer for every chunk. Generative AI voices are mathematically perfect. If you calculate the variance of the d-vector over 10 consecutive chunks, a synthetic voice will have near-zero variance. A biological human will exhibit slight natural variance due to breath and emotion. A variance below a specific $\epsilon$ is mathematically flagged as synthetic.

**The Score Fusion Layer:**
Fuse the logits from 2A, 2B, and 2C. Do not just average them. Train a lightweight Multi-Layer Perceptron (MLP) or use logistic regression on a validation set to learn the optimal score-level fusion weights.

### Module 3: Acoustic Urgency & Cognitive Stress

Vishing relies on inducing panic. When humans panic, their autonomic nervous system causes involuntary shifts in their vocal tract muscles, altering their paralinguistics independently of the words they are saying.

**The Researcher Implementation:**

1. **Feature Extraction (eGeMAPS):** Do not learn features from scratch. Use **OpenSMILE** to extract the Extended Geneva Minimalistic Acoustic Parameter Set (eGeMAPS). This gives you a low-dimensional (88-feature) vector per chunk containing:
* **F0 (Pitch) contours:** Scammers artificially elevate pitch.
* **Jitter (Frequency instability) & Shimmer (Amplitude instability):** Indicators of cognitive load and stress.
* **Harmonics-to-Noise Ratio (HNR):** Drops when speech is forced or aggressive.
* **Formant frequencies (F1, F2, F3):** Track shifts in vowel articulation speed.


2. **Back-end Classifier:** Because the feature space is tabular and highly structured, deep learning is unnecessary and will slow down inference. Train an **XGBoost** or **LightGBM** classifier on these vectors. They map non-linear relationships instantly and have inference times under 10ms on CPU.

### Deployment & Latency Optimization (Critical for Production)

AI researchers often build heavy models that cannot run in real-time. To ensure PHAROS meets the sub-1.5 second latency requirement:

1. **Quantization:** Quantize the ResNet-34 and SSL (WavLM) weights from FP32 to **INT8** or **FP16**.
2. **TensorRT/ONNX:** Export all PyTorch models to **ONNX Runtime** or **NVIDIA TensorRT**. This bypasses Python's GIL and PyTorch's execution overhead, often yielding a 3x to 5x speedup during inference.
3. **Memory Management:** The 1-second rolling buffer must be a zero-copy memory space (e.g., utilizing `multiprocessing.shared_memory` in Python) so the Diarization, LFCC, and SSL modules read from the exact same byte array simultaneously without duplicating the audio matrix in RAM.

--- 

### What remains for Track A? (The Model Weight Training)

Right now, the architecture, feature extractors, and data flows are 100% complete. However, your **classifiers** are currently using placeholder heuristics instead of learned weights.

To turn this from a "prototype" into a "defendable capstone deliverable", you will need to do the actual ML training phase later (usually in a separate notebook). Here is exactly what is left for Track A:

**1. Train the Biological Flaw Model (Module 2A):**

* **The Task:** We are extracting LFCCs perfectly, but we haven't trained the ResNet-34 classifier to understand them.
* **The Action:** You will download the **ASVspoof 2021 or 2024 (Logical Access)** dataset. You will run our LFCC extractor over the dataset and train a PyTorch ResNet-34 model to output `1` (Deepfake) or `0` (Human). You will save these weights as an `.pth` file and load it into this pipeline.

**2. Train the Acoustic Urgency Model (Module 3):**

* **The Task:** We are extracting 88 features via OpenSMILE, but the system doesn't know what a "panicked" feature vector looks like.
* **The Action:** You will download an emotional speech dataset like **RAVDESS** or **IEMOCAP**. You will label the "Fear/Angry" classes as "Urgent" and train an **XGBoost** model on those 88 features. You save the `.json` XGBoost weights and load them into our pipeline.

**3. Train the Late Fusion Layer:**

* **The Task:** Right now, I hardcoded the fusion `(0.45 * synth_threat) + (0.30 * swap_threat)...`.
* **The Action:** Once your sub-models are trained, you will run a validation dataset through all of them, and train a Logistic Regression model to learn the *actual* optimal weights for combining those scores, rather than relying on human guessing.

---

### Phase 1: Training the Biological Flaw Model (Module 2A)

1. **Dataset Acquisition:** Download the ASVspoof 2021 Logical Access (LA) dataset. This specific dataset is essential because it incorporates real-world telephony artifacts like VoIP and PSTN encoding, which perfectly mirrors the vishing environment you are targeting.
2. **Data Slicing:** Because your production pipeline operates on rolling 1-second chunks, you must slice the ASVspoof audio files into 1-second overlapping windows *before* extracting features.
3. **Feature Extraction:** Run these 1-second chunks through your `extract_biological_features` (Torchaudio LFCC) function to generate the training tensors.
4. **Model Architecture:** Initialize a standard PyTorch ResNet-34 model and modify the final fully connected layer to output 2 classes (Bona Fide vs. Spoof).
5. **Loss Function Optimization:** Standard Cross-Entropy is not aggressive enough for deepfake detection. Implement Additive Margin Softmax (AM-Softmax) to maximize the boundary between human and synthetic voices in the latent space:

$$L_{AM} = - \frac{1}{N} \sum_{i=1}^{N} \log \frac{e^{s(\cos\theta_{y_i} - m)}}{e^{s(\cos\theta_{y_i} - m)} + \sum_{j \neq y_i} e^{s\cos\theta_j}}$$


6. **Export:** Train until convergence, then save the weights via `torch.save(model.state_dict(), 'resnet34_lfcc_vishing.pth')`.

### Phase 2: Training the Acoustic Urgency Model (Module 3)

1. **Dataset Acquisition:** Download the RAVDESS dataset. It contains 7,356 files of 24 professional actors vocalizing lexically-matched statements across various emotional intensities.
2. **Binary Mapping (The Labeling Strategy):**
* Filter the files for "Angry" (Emotion Identifier `05`) and "Fearful" (Emotion Identifier `06`). Map these to `Class 1` (Urgent/Malicious Intent).
* Filter the files for "Calm" and "Neutral" (Emotion Identifiers `01` and `02`). Map these to `Class 0` (Safe/Normal).


3. **Feature Extraction:** Pass these isolated `.wav` files through your `extract_urgency_features` (OpenSMILE eGeMAPS) function to get an 88-dimensional tabular dataset.
4. **Model Training:** Load the tabular data into XGBoost. Set the objective parameter to `binary:logistic` to output a probability score representing panic/stress.
5. **Export:** Save the trained tree ensemble as `xgboost_urgency.json`.

### Phase 3: Training the Late Fusion Layer

1. **Validation Pipeline:** Create a held-out validation dataset comprising a mix of safe human calls, deepfake injections, and high-stress real human calls.
2. **Generate Sub-Scores:** Pass this dataset through your complete Acoustic Engine. Do not calculate the final score; instead, record the raw mathematical outputs for every chunk: `speaker_swap_dist`, `synthetic_variance`, ResNet-34 Deepfake Probability, and XGBoost Urgency Probability.
3. **Logistic Regression:** Train a `scikit-learn` Logistic Regression model (or a lightweight Multi-Layer Perceptron) using these four values as your input features against the ground truth labels (1 for Scam, 0 for Safe).
4. **Implementation:** Replace the hardcoded arithmetic inside your `compute_acoustic_threat_score` function with `fusion_model.predict_proba([features])[0][1]`.

---

### What You Missed (Research Gaps to Address)

While your architectural pipeline is structurally sound, your ML training plan requires these three researcher-grade refinements to hold up during a capstone defense:

* **Benchmarking Metrics:** Standard accuracy is a flawed metric for anomaly detection. You must evaluate your ASVspoof ResNet-34 model using the **Equal Error Rate (EER)** and the **minimum tandem Detection Cost Function (min t-DCF)**, as these are the strict gold standards established by the ASVspoof 2021 challenge.
* **Domain Adaptation for RAVDESS:** RAVDESS is recorded in a clean studio environment (North American accent, high-fidelity microphones). Because PHAROS runs on telephonic audio, you must pass the RAVDESS training data through your `apply_telephony_bandpass` function *before* extracting the OpenSMILE features. If you skip this, the XGBoost model will fail to recognize urgency in muffled phone calls due to domain shift.
* **Class Imbalance Handling:** Deepfake datasets inherently contain far more spoofed samples than bona fide human samples. You must implement `WeightedRandomSampler` in your PyTorch DataLoader during Phase 1 to prevent the ResNet from biasing toward the majority class.