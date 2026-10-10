# PHAROS dialogue dataset v2

Replaces `seed_corpus.jsonl` (99.6% non-scam voice-assistant text). One JSON object per line in `*.jsonl`.
Validate any file with: `python ../tools/validate_dialogues.py file.jsonl`.

```json
{"id": "p_digital_arrest_01", "label": "scam", "scenario": "digital_arrest", "family": "digital_arrest/cbi_parcel",
 "language": "hinglish", "script": "roman", "hard_negative": false,
 "turns": [{"t": 0, "spk": "remote", "text": "...", "risk": 2, "intents": ["authority_impersonation"],
            "entities": [{"text": "CBI", "type": "ORG"}]}],
 "first_risk_turn": 0, "compromise_turn": 7}
```

| Field | Meaning |
|---|---|
| `label` | `scam` or `benign` (call-level truth) |
| `scenario` / `family` | taxonomy id / sub-family. **Splits are made by `family`, never by row**, so near-duplicates can't straddle train and test (the leakage that made the old 0.97 F1 meaningless). |
| `language` / `script` | `en hi pa hinglish punglish` / `roman devanagari gurmukhi mixed` |
| `spk` | `remote` = the other party (what the engine analyses), `local` = the phone's owner. Matches the app's two channels. |
| `risk` | 0 none, 1 mildly suspicious, 2 clear scam indicator, 3 critical ask (OTP/PIN/transfer/install app) |
| `intents` | any of `authority_impersonation financial_coercion isolation_tactic urgency_pressure credential_request remote_access_request threat` |
| `first_risk_turn` | first turn with `risk>=2` (null for benign): ground truth for **time-to-alert** |
| `compromise_turn` | turn where the victim complies (shares OTP, agrees to pay or install) or null: an alert must fire **before** this |
| `hard_negative` | benign call that contains scam-like words (delivery OTP, real bank fraud alert, family money request) |

**`family` means "story", not "language variant".** The same scam script written in English, Hinglish, Hindi and
Punjabi shares one family, so a held-out family never leaks into training through a translation.
`note: "mirrors rXX"` marks the few dialogues I wrote after reading a real recording (`Recordings/rXX`); they are
excluded (`train_intent.py --no-mirrors`) whenever the real recordings are used as the independent test.

**Authoring:** `authoring.py` (R/L/D helpers) + `batch_NN_*.py` (each exposes `DATA`) -> `python build.py` writes
`dialogues.jsonl` and validates it. Hindi/Punjabi text was written by an AI and has **not** been reviewed by a native
speaker yet; treat it as a draft.

Entity types: `ORG` (impersonated body), `TOOL` (remote-access app), `DOC` (Aadhaar, PAN, card), `CRED` (OTP, PIN, CVV), `AMOUNT`.

## Scam scenarios (taxonomy)
`digital_arrest` (CBI/ED/police/customs/TRAI "case against you", stay on video call, transfer to "safe account") ·
`kyc_bank` (card/KYC block, OTP, card details) · `courier_customs` (parcel seized, fee) ·
`utility_disconnection` (electricity/gas/SIM cut tonight, app install) · `lottery_prize` (KBC/lottery, processing fee) ·
`tech_support_refund` (refund/overpayment, AnyDesk/QuickSupport) · `relative_distress` (accident/arrest, urgent money, secrecy) ·
`investment_task_job` (part-time tasks, trading, deposits) · `loan_app` · `tax_insurance_refund`.

## Benign scenarios
`legit_bank_info`, `bank_fraud_alert` (hard), `legit_delivery` (delivery OTP, hard), `family_money` (hard),
`customer_care`, `appointment_reminder`, `telemarketing`, `friends`, `work`.

## When these become audio
Render `remote` and `local` turns as two **separate** tracks, then run each through
`../tools/telephony_channel.py`. Match the real channels the app records:
`remote` gaps are a low noise floor (about -72 dBFS), `local` gaps are **exact digital zeros** (the modem gates VOICE_UPLINK).
