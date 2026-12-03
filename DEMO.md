# Demo day runbook

## A. Train the GPU models (once, the day before; about 2.5 to 3.5 hours, mostly unattended)

**Status, 1 December:** the voice part has been run (both weight files and `voice_calibration.json` are in `Drive/asvspoof`; do not repeat it). The intent-committee part crashed at its first step in that run (a missing folder, now fixed), so no table with BGE-m3 and MuRIL exists yet and the committee stays **off** (a smaller TF-IDF + e5-small combination was measured on the laptop and not enabled, see `ENGINE.md`). To get it, run only `pharos-engine/colab/07_advanced_models.ipynb` with the current `pharos-engine.zip` (about an hour on a T4). It is optional: the demo works without it.

1. On the laptop (already done if `pharos-engine.zip` exists and is current): `cd pharos-engine` then `python tools/make_bundle.py --with-model`.
2. In [Colab](https://colab.research.google.com): **File > Upload notebook** > `pharos-engine/colab/09_train_all.ipynb`.
3. **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**.
4. Upload `pharos-engine.zip` when asked and allow Google Drive. Keep the tab open and the laptop awake.
5. After section 5/5, check the printed calibration (`real_called_fake` should be small, `fake_caught` high) and that `Drive/asvspoof/` holds `voice_v2.pth`, `voice_ssl.pth` and `voice_calibration.json`.
6. The last table compares the intent committee with TF-IDF. Note the numbers. Leave the committee off unless the stack row is clearly better on benign warnings without losing scam recall.

If the session dies part-way, whatever was already copied to Drive is kept; notebook `02` uses what it finds.

## Phone checklist (the day before)

| Check | Why |
|---|---|
| A SIM is inserted and shows a network | The app can only be signed into with the SIM's number ("No SIM card found" otherwise), and a cellular demo call needs it |
| Sign in to the app yourself and see the home screen | The dashboard, with the full alert text, is behind sign-in |
| **Settings > Notifications > Notification pop-up style > Detailed** | With Samsung's *Brief* style an alert is a small pill that slides in and disappears; an audience will not read it |
| **Preferences > Keep chunks on disk (debug)** is off | On, it saves the audio of every call, including real ones, on the phone |
| Do Not Disturb off; ring/vibrate on if you want the alert to be felt | |

## B. Start the engine (30 to 45 minutes before the panel)

1. Upload `colab/02_engine_server.ipynb`, choose **T4 GPU**, **Run all**. Upload the zip, log in to Hugging Face (accept the IndicConformer terms once), allow Drive.
2. Read the lines it prints before the address:
   - `voice check:` must name a `.pth` file, not `*** OFF`.
   - `online weight learning: ON`, `intent committee: off` (unless you chose to turn it on).
3. On the phone: **Preferences > AI engine** > enter `ENGINE ADDRESS` and `ACCESS TOKEN` > **Save & test connection**. Expect `Engine ready: large-v3 on cuda + Indic + voice check + learning`.
4. The home screen must say **Protected**. If it says *Not protected*, tap the fix it offers.

## C. Rehearse with real calls (do not skip this)

Tell the person on the other end that the call is being analysed by a research prototype, and get their agreement.

With two phones: the caller phone (A23) dials the demo phone (M33). Neither needs a USB cable; the M33 only needs internet (Wi-Fi or mobile data) to reach the engine. As of 1 December this exact call path has not been verified with the current build, so make the first rehearsal early.

1. **Harmless call, 1 to 2 minutes**, ordinary talk. Expected: no alert. Then run notebook cell 4 and look at `voice=` in the log lines for your caller.
   - If `voice=` stays low (under about 0.3): fine.
   - If a real person scores above 0.5: set `VOICE_CHOICE = 'cnn'` in cell 3 and run it again (new address, re-enter it on the phone). If still high, use `'off'`.
2. **Scam call**: the caller reads the script below naturally. Expected: a warning, then SCAM.
3. Press **Real scam** on the alert. Run cell 5: the version number and drift show the weights changed.
4. Press **False alarm** after any call that alerted wrongly.
5. Record the screen of one successful rehearsal. It is your backup if the network or Colab fails in front of the panel.

### Scam script (English; this wording reached SCAM in the server test with synthesized speech)

> Hello, good morning. I am calling from the HDFC bank security department. We have noticed an unauthorised transaction of forty thousand rupees on your account. To stop this transaction you have to verify your account immediately. Please install the AnyDesk app on your phone so that I can help you. After that, tell me the one time password that you received on your mobile. Do it right now, otherwise your account will be blocked today. Do not disconnect the call and do not tell anyone about this.

Never use real account details, a real OTP or a real card number on a demo call.

## D. In front of the panel

1. Show **Protected** on the home screen.
2. Harmless call first (silence is a result: it did not cry wolf).
3. Scam call. Point at the reason, the quoted phrase ("based on") and "mentions".
4. Press **Real scam**, then show cell 5 (weights changed), and that `rollback?to=0` restores them.
5. Optional, only if it worked in rehearsal: play `demo_ai_caller.wav` from another device into a call. Say that this voice comes from a generator the detector trained on, so it is the easy case.
6. **Tell the panel about the trusted contact warning before you start**, as a feature of its own: "if the engine misses a call, someone the user trusts can warn them from their own phone, and the alert says it came from that person." It is a person's warning, never an engine result (app `README.md`, "Trusted contact warning").

## E. No second caller: demonstrate with a recording

Play a call recording through the phone's own speaker and let the app capture it with the microphone. Media volume 5 of 15 was loud enough in a quiet room. Start capture from the dashboard (or Developer tools), then play the file. If the original recordings are not available, a re-voiced version made from `Recordings/transcripts/` works for showing the pipeline, but **say that it is synthetic speech**: one text-to-speech voice, no telephone channel.

## F. If something goes wrong

| Problem | Do |
|---|---|
| "PHAROS is not checking this call" / engine unreachable | Check the Colab tab. Re-run cell 3, enter the new address and token on the phone |
| Colab gives no GPU | Wait and retry, or another Google account. A laptop CPU cannot keep up with a live call: show the rehearsal recording |
| Alerts on a harmless call | Press **False alarm**. If the reason was the voice, see C1 |
| No alert on the scam call | In rehearsal: speak the whole script at normal pace and check the engine card shows the words it heard. In front of the panel: say it was missed and show what the engine heard. You may then send the trusted contact warning, saying that this is a person warning the user, not the engine. Or show the recording of your successful rehearsal, **introduced as a recording**. Do not expect **It was a scam** to make a repeat call alert: in a small test it raised scores slightly and changed no level (`ENGINE.md`) |
| Phone shows `unauthorized` in `adb` | Developer options > Revoke USB debugging authorisations, toggle USB debugging, replug, tap Allow. The live demo itself does not need `adb` |

## G. What to say honestly if asked

- The training dialogues are synthetic, by one author; Hindi and Punjabi were AI-assisted and not reviewed by a native speaker.
- There are only ten real recordings, all role-played.
- The weights do change from user answers, but in simulation the accuracy gain came from the retrieval memory, not the weight updates; the safeguards on the updates are what protect against wrong answers.
- MuRIL, BGE-m3 and the committee: they are built but **not** in the live engine. Quote only the numbers in `ENGINE.md` ("Dense members against the shipped model") or the combined table from your own run of notebook `07`. BGE-m3 and e5-small alone scored below the shipped model; MuRIL has no like-for-like result.
- The voice-detector tables in `ENGINE.md` were measured on earlier weights. For the retrained ones quote only `voice_calibration.json`, and say it was measured on a simulated phone channel.
- Speaker tracking and eGeMAPS urgency were built, tested and left out because they did not work well enough on real audio.
- A trusted contact warning is a person pressing a button on a second, paired phone. It says nothing about how well the engine detects scams, and it must not be counted in any result.
