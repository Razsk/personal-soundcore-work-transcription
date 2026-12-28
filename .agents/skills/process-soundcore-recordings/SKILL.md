---
name: process-soundcore-recordings
description: Process Anker Soundcore Work audio recordings in this workspace using cloud-only Antigravity-native audio transcription (via Antigravity CLI `agy` or chat, 0% local CPU ML load) with optional local sherpa-onnx speaker diarization. Writes structured JSON + Markdown transcripts to 04_transcripts/, summaries/action items to 05_outputs/, and moves finished audio to 03_processed/.
---

# Process Soundcore Recordings

Use this workflow whenever asked to transcribe, summarize, or process Soundcore Work recordings (`.ogg` or `.mp3`), or when correcting speaker names in transcripts.

## Workspace Layout

- `00_profiles/people.json` — Editable directory of people (`id`, `name`, `relationship`, `role`, `company`, `aliases`, `notes`, `samples`).
- `00_profiles/dictionary.json` — Custom transcription dictionary (`id`, `term`, `category`, `aliases`, `pronunciation`, `notes`, `case_sensitive`) for domain terms, acronyms, product names, and misheard-phrase corrections.
- `00_profiles/embeddings/<person_id>.json` — Normalized WeSpeaker voiceprint embeddings (managed by `scripts/speaker_profiles.py`).
- `00_profiles/unidentified/<stem>/SPEAKER_XX.wav` — Extracted preview clips for confirming unknown speakers.
- `01_inbox/` — Incoming raw audio from `scripts/sync_soundcore.mjs`.
- `02_to_process/` — Audio queued for processing.
- `03_processed/` — Completed raw audio archive.
- `04_transcripts/` — `<stem>.transcript.json` and rendered `<stem>.md`.
- `05_outputs/` — `<stem>.summary.md`.
- `.state/diarization/<stem>.json` — Cached diarization segments and voiceprint matches.

## Processing Procedure

1. **Locate recordings to process**
   - Check `02_to_process/` first. If the user asks to process recordings from `01_inbox/`, move the selected file(s) into `02_to_process/` first (unless they ask to leave them in place).

2. **Skip local CPU diarization by default (cloud-only mode)**
   - Do **NOT** run `scripts\speaker_profiles.py diarize` by default—local `sherpa-onnx` CPU inference can overheat the CPU.
   - Only run `diarize` if the user explicitly asks for local voiceprint diarization.
   - Instead, identify distinct speakers (`SPEAKER_00`, `SPEAKER_01`, ...) directly while listening to the audio in Step 4, setting `"score": null` and `"preview_clip": null` in `speakers`.

3. **Load people & dictionary context**
   - Read `00_profiles/people.json` so you know exact names, roles, companies, relationships, and aliases (useful for spelling domain terms, identifying known speakers from context, and attributing names properly).
   - Also read `00_profiles/dictionary.json` (if it exists) so you use exact canonical spellings for custom terms, acronyms, product/company names, and known misheard aliases.

4. **Transcribe natively via `read_file`**
   - Read the raw audio file using `read_file` with `AudioOptions`.
   - For recordings longer than 25 minutes, read in consecutive 25-minute windows (`1500000` ms) until the end.
   - Transcribe verbatim in the spoken language(s) (Danish, English, or mixed — do not translate unless asked).
   - Estimate clean `start`/`end` timestamps (in seconds) and assign consistent speaker IDs (`SPEAKER_00`, `SPEAKER_01`, ...). Match to a person in `00_profiles/people.json` when clear from context (`status: "suggested"` or `"confirmed"`), otherwise label as `Speaker 1`, `Speaker 2`, etc. (`status: "unknown"`).

5. **Write `04_transcripts/<stem>.transcript.json`**
   Use this exact schema so `scripts/speaker_profiles.py` and `scripts/profiles_ui.mjs` interoperate cleanly:
   ```json
   {
     "version": 1,
     "recording_stem": "<stem>",
     "title": "<concise descriptive title>",
     "category": "<e.g. Work Meeting | Personal / Discussion | 1:1 | Brainstorm | Voice Memo>",
     "tags": ["<subject-tag-1>", "<subject-tag-2>"],
     "summary": "<2-3 sentence executive summary>",
     "key_topics": ["<topic 1>", "<topic 2>"],
     "action_items": ["<action item if any>"],
     "source_audio": "03_processed/<filename>",
     "recorded_at": "<YYYY-MM-DD HH:MM:SS>",
     "duration_sec": 158.2,
     "language": "da|en|mixed",
     "transcribed_at": "<ISO-8601 UTC>",
     "speakers": {
       "SPEAKER_00": {
         "person_id": "<id or null>",
         "name": "<confirmed/matched name or Speaker 1>",
         "status": "matched|suggested|confirmed|unknown",
         "score": 0.78,
         "suggested_name": "<optional name or null>",
         "preview_clip": "00_profiles/unidentified/<stem>/SPEAKER_00.wav"
       }
     },
     "segments": [
       {
         "start": 0.4,
         "end": 6.2,
         "speaker": "SPEAKER_00",
         "text": "Exact spoken text..."
       }
     ]
   }
   ```

6. **Render `04_transcripts/<stem>.md`**
   ```powershell
   .\.venv\Scripts\python.exe scripts\speaker_profiles.py rebuild-transcript "<stem>"
   ```
   *(Pure JSON-to-Markdown rendering—instant, no ML models or CPU load.)*

7. **Write `05_outputs/<stem>.summary.md`**
   Include:
   - Recording metadata (date, duration, language, participants)
   - Executive Summary
   - Key Discussion Points
   - Decisions
   - Action Items (with owner if known)
   - Unidentified Speakers (if any speaker is `unknown` or `suggested`, link their preview clip and remind the user they can tag them via `node scripts/profiles_ui.mjs` or by telling Antigravity).

8. **Archive raw audio**
   - Move the audio file from `02_to_process/<filename>` to `03_processed/<filename>`.

## Handling Speaker Corrections in Chat

When the user says something like *"Speaker 1 in `<stem>` is Henrik from Nordisk"* or *"That was me"*:
```powershell
.\.venv\Scripts\python.exe scripts\speaker_profiles.py assign --recording "<stem>" --speaker "SPEAKER_00" --person "Henrik" --create --relationship colleague --company "Nordisk"
```
This automatically:
1. Creates/updates the person in `00_profiles/people.json`.
2. Enrolls `00_profiles/unidentified/<stem>/SPEAKER_00.wav` into their voiceprint embedding (`00_profiles/embeddings/`).
3. Updates `.state/diarization/<stem>.json`, `04_transcripts/<stem>.transcript.json`, regenerates `04_transcripts/<stem>.md`, and updates whole-word old labels in `05_outputs/<stem>.summary.md`.
