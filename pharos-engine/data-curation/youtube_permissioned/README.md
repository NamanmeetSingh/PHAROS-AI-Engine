# YouTube Permissioned Data Bucket

Use this folder only for creator-permissioned YouTube data.
Keep it isolated so it can be included or excluded safely.

## Structure

- `audio/`: MP3 files (one file per clip)
- `transcripts/`: UTF-8 `.txt` transcripts aligned to the same clip IDs
- `metadata/permissions.csv`: evidence of permission and provenance

## Naming Convention

Use a stable clip id for every sample:

- Audio: `ytp_<channel>_<videoid>_<startMs>_<endMs>.mp3`
- Transcript: `ytp_<channel>_<videoid>_<startMs>_<endMs>.txt`

## Required Metadata (permissions.csv)

Every clip must have a row in `metadata/permissions.csv` containing:

- `clip_id`
- `youtube_url`
- `channel_name`
- `video_id`
- `permission_type` (email / DM / contract)
- `permission_evidence_path` (local path to screenshot/pdf)
- `permission_date`
- `license_or_terms`
- `transcript_source` (manual / ASR / creator-provided)
- `notes`

If permission status changes, remove or quarantine affected clips immediately.
