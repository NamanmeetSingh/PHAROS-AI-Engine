# PHAROS: deployment runbook

Two parts: the **Android app** (captures the call, shows the alert) and the **engine server** (turns audio chunks into a verdict). They talk over HTTPS with a shared token.

```
phone (rooted, app installed as a privileged app)  --- 3 s chunks, raw PCM16, X-Pharos-Token --->  engine (GPU: Whisper large-v3 + IndicConformer + text model + fusion)
        <--- {level, score, reason, evidence} (about 1.4 s later) ---
```

## 1. The app

| Step | Command (from the app repo) |
|---|---|
| Build | `flutter build apk --release --target-platform android-arm64` (Flutter 3.44, JDK 17, Android SDK 36) |
| Tests | `flutter analyze && flutter test` ; `cd android && ./gradlew :app:testDebugUnitTest` |
| First install (needs Magisk, one reboot) | `tools/privapp.sh install --reboot`, unlock the phone, then `tools/privapp.sh grant` and `tools/privapp.sh status` |
| Update later (no reboot, keeps the privileges) | `adb install -r build/app/outputs/flutter-apk/app-release.apk` |
| Undo | `tools/privapp.sh remove --reboot` |

Why privileged: Android only lets system apps record the other side of a call (`CAPTURE_AUDIO_OUTPUT`); the module installs the app systemlessly, nothing on `/system` is modified.
After a reboot the phone asks for its PIN before the app can start; open PHAROS once so the service starts.

First run on a phone: allow the Phone permission (`tools/privapp.sh grant` does it too), then **Sign up** with your name and a password for the SIM number the app shows (read from the SIM; with two SIMs pick one in the dropdown). The account lives on the phone only: name plus a salted hash of the password, one account per SIM number. "Forgot password" sets a new password for a SIM that is in the phone. Then
Preferences > AI engine: engine address, access token, **Save & test connection** (it must say "Engine ready: ..."), then the switch **Send call audio to the engine** (asks for consent).
The home screen's status banner and the **Setup checklist** (button next to Open Dashboard) do all of this step by step and show *Protected* only when the engine really answers.
Language: Preferences > Language (English, Hindi, Punjabi); the app, the notifications and the alert reasons follow it.
The defaults are 3 s chunks with 1 s overlap, cellular source `VOICE_CALL` split into the caller and you.

## 2. The engine

**Recommended for the demo: Google Colab, T4 GPU** (`colab/02_engine_server.ipynb`).
1. Runtime > Change runtime type > T4 GPU. Run cell 1 and upload `pharos-engine.zip` (rebuild it with `python tools/make_bundle.py --with-model` after any code change).
2. Cell 2: Hugging Face login (the IndicConformer model is gated: accept its licence on its model page first).
3. Cell 3: starts the server and a Cloudflare tunnel, **checks that the public address accepts the token**, then prints `ENGINE ADDRESS` and `ACCESS TOKEN`. It is safe to re-run (it stops anything left from before). A watchdog restarts a dropped tunnel and prints the new address in that cell.
4. Put the address and token into the app (step above). To use the voice-clone check, mount Drive before cell 3 (`voice_ssl.pth` is used with threshold 1.3, else `voice_v2.pth`).
5. Start it about 10 minutes before the call and keep the tab open: free Colab drops idle runtimes. If it does, run the notebook again and send the new address and token.

Other places that work with the same code: a Kaggle T4 notebook (same cells), any GPU VM (`pip install -r requirements-server.txt`, then `PHAROS_TOKEN=... PHAROS_DEVICE=cuda PHAROS_ASR=large-v3 PHAROS_INDIC=1 uvicorn server:app --host 127.0.0.1 --port 8765` behind an https reverse proxy),
or the laptop over USB as a last resort (`adb reverse tcp:8765 tcp:8765`, address `http://127.0.0.1:8765`; CPU Whisper-small takes 4-6 s per chunk, so alerts come about 10 s later and Hindi/Punjabi is not available without the gated model).

Server settings (environment): `PHAROS_TOKEN` (required), `PHAROS_DEVICE`, `PHAROS_ASR`, `PHAROS_INDIC`, `PHAROS_VOICE` + `PHAROS_VOICE_THR`, `PHAROS_ADAPT=1` (learn from the Real scam / False alarm buttons), `PHAROS_MODEL`, `PHAROS_KB`, `PHAROS_LOG_TEXT=1` (debug only: prints what was heard).
Optional since v2.2 (all off or absent by default; the engine then behaves exactly as v2.1): `PHAROS_NER=path|0` (entity evidence, default `models/ner.joblib`, needs `sklearn-crfsuite`), `PHAROS_ENSEMBLE=dir` (the committee trained by `colab/07_advanced_models.ipynb`; enable only if its comparison table beats the TF-IDF member), `PHAROS_ONLINE=1` (the intent heads also change their weights from the answers; measured as no better than the retrieval memory alone, so opt-in; needs the bundle's replay memory, `python train/add_replay.py models/intent.joblib`), `PHAROS_ONLINE_RESIDUAL=1`, `PHAROS_STATE=dir` (learned state, versions, knowledge base; on Colab a folder on the mounted Drive survives a runtime reset). `GET /v1/online` and `POST /v1/online/rollback?to=N` (token required) show and undo what was learned.

## 3. What happens to the data

| Data | Where it goes |
|---|---|
| Call audio | Phone -> engine over HTTPS only while the switch is on (the app allows plain http only to `127.0.0.1`). The engine keeps it in memory while a chunk is processed and writes nothing. |
| What was said | Not logged (unless `PHAROS_LOG_TEXT=1`). Returned to the phone as the verdict text. |
| User feedback | `feedback.json`: which sensitivity setting was used and whether the user said scam or not. `kb_live.json`: the most telling text windows of confirmed calls, with every run of digits replaced by `<num>`. Both stay on the engine's disk (on Colab: the temporary disk). |
| Contact us | The text of the query, the user's name, mobile number and app version go into an SMS the user sends from their own messaging app to 7973412719. Nothing is sent by PHAROS itself. |
| Language | Phone only (`Settings.lang`). |
| Account | Phone only (`accounts.json`: name and a salted, iterated SHA-256 of the password, per SIM number). The SIM numbers are read from the phone and are not sent anywhere. |
| Token | A fresh random token per Colab run; compared in constant time; the engine has no public API docs. |

Use it only for calls where everyone on the call has agreed to be analysed.

## 4. Live-call checklist

1. Engine running, **Save & test connection** says "Engine ready: large-v3 on cuda + Indic" (and "+ voice check" if mounted).
2. Preferences: engine switch on; Capture Lab shows `VOICE_CALL` for cellular; the dashboard shows **ENGINE ONLINE** when a call is active.
3. Place or answer the call. The dashboard shows CALL = CELLULAR, CAPTURE = RECORDING, the Engine card with what was heard. The home banner must say **Protected**.
4. Expected: a heads-up notification and vibration at *warn* and again at *scam*, with the reason and `based on: "..."`. If the engine goes away, one notification says PHAROS is not checking the call.
5. The alert disappears after 60 s; when the call ends a summary notification appears (about as long after the end as the engine needs to finish the last chunks). Press Real scam / False alarm on the alert, the summary or the dashboard card (this trains the sensitivity setting and the retrieval memory). Everything from the call is cleared when the next call starts.

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Test connection: "Reachable, but the access token is wrong" | The token changed (a new Colab run) or the address belongs to an older server. Take the address and token from the same cell output. |
| "Cannot reach the engine" | Colab dropped (run the notebook again), the phone has no data, or the address was mistyped. |
| Alerts arrive late | Check the Engine card's round-trip time: above 3 s means a slow link or a CPU engine. |
| No chunks at all | Capture Lab: `VOICE_CALL` must show AUDIO; reinstall as a privileged app if not. |
| Engine log shows nothing about calls | By design: the text of calls is not logged. Chunk lines (level, score, timings) are. |

## 6. Reproduce the evidence

`python train/train_intent.py --no-mirrors --extra data-v2/asr_roundtrip.jsonl` (grouped cross-validation, fusion tuning, per-language table; flags `--no-l1 --no-l2 --no-noisy-train --extra-eval-only` are the ablations), `python train/ablate.py cache/oof.pkl`, `python -m pharos.replay --eval ...` (real recordings from cached transcripts),
`python tools/remote_replay.py <address> <token> --chunk 3 --overlap 1` (latency through the real network), `python tools/make_figures.py`. Self-checks: `python -m pharos.fusion|prosody|text|feedback|vad|engine|acoustic`.
Results and their limits are in `ENGINE.md`.

## 7. Verified and not verified

| Verified | Not verified yet |
|---|---|
| Home status banner, setup checklist, Hindi and Punjabi screens and notifications, 60 s alert timeout, call-summary notification with answer buttons (full chain with a local engine: playback into the microphone, alert, summary, answer reached `/v1/feedback`), contact page opening the SMS draft (not sent); Cellular capture as two channels on a Galaxy M33 (Android 14, Magisk); engine round trip from the phone to a Colab T4 (1.4-2.7 s); alert notification + vibration; feedback loop; local account; app and engine unit/self tests; the 10 recordings (7/7 scam alerted, 3/3 benign safe) | **A live cellular call with the engine on** (incoming and outgoing); VoIP calls (WhatsApp etc.); other phone models and Android versions; battery use over a long call; more than one call at once on the server; a fake voice heard over a real call |
