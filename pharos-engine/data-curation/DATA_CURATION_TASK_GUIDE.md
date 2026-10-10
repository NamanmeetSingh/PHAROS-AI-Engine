# Seed Corpus Task Guide

This folder now supports generation of:

- `seed_corpus.jsonl`

with each record in the required schema:

- `{id, source, license, language, text, tactic_type}`

## Included Source Mapping

1. Kaggle scam-tactic English reference
- Path: `scam-non-scam-kaggle/English_Scam.txt`
- Path: `scam-non-scam-kaggle/English_NonScam.txt`
- Mapping:
  - `source = kaggle_scam_tactic_english`
  - `language = en`
  - `tactic_type = scam` (from `English_Scam.txt`)
  - `tactic_type = non_scam` (from `English_NonScam.txt`)
  - `license = Kaggle-unknown-verify`

2. Hinglish code-mixed style reference
- Paths under `hinglish-top-dataset/`
- Mapping:
  - `source = hinglish_code_mixed_human` or `hinglish_code_mixed_synthetic`
  - `language = hi-en`
  - `text = cs_query` (fallback to `en_query` if missing)
  - `tactic_type = style_reference`
  - `license = Unknown-verify`

3. Common Voice Hindi/Punjabi benign baseline
- Hindi path currently present:
  - `1781715680033-cv-corpus-26.0-2026-06-12-hi/cv-corpus-26.0-2026-06-12/hi/train.tsv`
- Punjabi path expected by script (optional):
  - `cv-corpus-26.0-2026-06-12-pa/cv-corpus-26.0-2026-06-12/pa/train.tsv`
- Mapping:
  - `source = common_voice_hi` or `common_voice_pa`
  - `language = hi` or `pa`
  - `text = sentence`
  - `tactic_type = benign_baseline`
  - `license = CC0-1.0`

## Build Command

From this directory, run:

```powershell
.\build_seed_corpus.ps1
```

Optional: to cap the very large synthetic Hinglish file during experimentation:

```powershell
.\build_seed_corpus.ps1 -MaxSyntheticRows 5000
```

## YouTube Data Policy for This Project

If you use YouTube data:

1. Get explicit creator permission first.
2. Keep all files under `youtube_permissioned/` only.
3. Track permission evidence in `youtube_permissioned/metadata/permissions.csv`.
4. Keep YouTube samples out of `seed_corpus.jsonl` unless legal review approves inclusion.

## Your MP3 + Transcript Question (Direct Answer)

- Yes, keep both:
  - MP3 for acoustic model training/evaluation
  - transcript text for text supervision and QA
- Place them here:
  - MP3: `youtube_permissioned/audio/`
  - transcript: `youtube_permissioned/transcripts/`
- Use matching clip IDs so they can be joined by filename.

## Batch Downloading Multiple YouTube Audio Files

Use `yt-dlp` with a URL list file.

1. Create `youtube_permissioned/metadata/permitted_urls.txt` with one URL per line.
2. Run:

```powershell
yt-dlp -a youtube_permissioned/metadata/permitted_urls.txt -x --audio-format mp3 -o "youtube_permissioned/audio/%(channel_id)s_%(id)s.%(ext)s"
```

This downloads multiple files in one command.

Important: only include URLs with verified permission.
