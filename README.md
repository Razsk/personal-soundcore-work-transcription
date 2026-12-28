# Anker Soundcore Work Pipeline

Workspace for syncing, transcribing, and processing Anker Soundcore Work audio recordings.

## Folder Structure

| Folder | Purpose |
| --- | --- |
| `00_profiles/` | Editable people directory (`people.json`), custom transcription dictionary (`dictionary.json`), enrolled voice samples (`samples/`), voiceprint embeddings (`embeddings/`), and preview clips for unknown speakers (`unidentified/`). |
| `01_inbox/` | Newly synced raw audio files landing from Soundcore Work. |
| `02_to_process/` | Raw audio files queued and waiting to be transcribed or processed. |
| `03_processed/` | Archive of raw audio files that have already been processed (to avoid re-processing). |
| `04_transcripts/` | Transcripts generated from recordings (`<stem>.transcript.json` and rendered `<stem>.md`). |
| `05_outputs/` | Derived outputs such as summaries, meeting notes, and action items. |

## Pipeline Flow

`01_inbox/` → `02_to_process/` → `03_processed/`

During processing, transcripts are written to `04_transcripts/` and derived outputs are saved to `05_outputs/`.

## Cloud Sync Setup & Usage

Because Soundcore Work does not offer a public API, [scripts/sync_soundcore.mjs](scripts/sync_soundcore.mjs) uses Playwright with a persistent Chromium session (`.state/browser-profile/`) to export raw audio from `https://ai.soundcore.com` into `01_inbox/`.

Downloaded recording IDs are tracked in `.state/sync-manifest.json`, so moving files out of `01_inbox/` into `02_to_process/` or `03_processed/` will never trigger re-downloads. Filenames include the timestamp, sanitized title, and short recording ID so recordings with identical titles never overwrite each other.

### 1. Sign in once (recommended)

```powershell
npm run login
```

A Chromium window opens to `ai.soundcore.com`. Sign in with your Soundcore email/password, Amazon, or Apple account. Once the dashboard loads, the session is saved locally inside `.state/browser-profile/`.

### 2. Optional `.env` configuration

Copy `.env.example` to `.env` if you want to override defaults or enable unattended headless re-login when a saved session expires:

- `SOUNDCORE_EMAIL` / `SOUNDCORE_PASSWORD` — optional; only used if redirected to `/login` during sync
- `SOUNDCORE_FORMAT` — `ogg` (raw default) or `mp3`
- `SOUNDCORE_INBOX_DIR` — destination folder (default `01_inbox`)
- `SOUNDCORE_HEADLESS` — `true` (default) or `false`
- `SOUNDCORE_STOP_AFTER_KNOWN` — stop scanning older items after N consecutive already-synced recordings (`0` scans all)

### 3. Sync recordings

```powershell
npm run sync:dry-run   # List recordings that would download without downloading
npm run sync           # Export new raw OGG files into 01_inbox/
npm run sync:mp3       # Export as MP3 instead of OGG
npm run sync:headed    # Watch the sync run in a visible Chromium window
npm run sync:full      # Ignore early-stop threshold and scan every recording
```

Manual one-click options:
- Double-click [Sync Now.cmd](Sync%20Now.cmd) in the project root (forwards any flags such as `--dry-run` or `--format mp3`)
- Click **Sync Cloud Now** in the header of the local web UI (`node scripts/profiles_ui.mjs` → `http://127.0.0.1:4321`)
- Run `.\scripts\run_sync.ps1` directly in PowerShell

Additional CLI flags supported directly by `node scripts/sync_soundcore.mjs`:
- `--limit <N>` — download at most `N` new recordings in one run
- `--force` — re-download recordings even if already in `.state/sync-manifest.json`
- `--inbox <dir>` — override the target folder
- `--login --sync` — log in interactively and immediately sync

### 4. Scheduling unattended runs

Use [scripts/install_schedule.ps1](scripts/install_schedule.ps1) to register a Windows Task Scheduler job under your regular user account (no administrator window needed). By default it runs daily at 09:00, hides the console window, skips overlapping runs, logs timestamped output via [scripts/run_sync.ps1](scripts/run_sync.ps1) to `.state/sync.log`, and automatically transcribes any newly arrived recordings via [scripts/transcribe_agy.ps1](scripts/transcribe_agy.ps1) (pass `--no-transcribe` to `run_sync.ps1` to sync only):

```powershell
# Register daily sync at 09:00 (default)
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\install_schedule.ps1"

# Register daily at a custom time (e.g. 08:30) and trigger an immediate run
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\install_schedule.ps1" -DailyAt 08:30 -RunNow

# Or use an interval in minutes instead of a daily time
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\install_schedule.ps1" -IntervalMinutes 60

# Remove the scheduled task
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\install_schedule.ps1" -Uninstall
```

You can also run [scripts/run_sync.ps1](scripts/run_sync.ps1) manually or pair it with Antigravity `/automation` or `/schedule`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_sync.ps1"
```

## Antigravity CLI Transcription (0% Local CPU ML) & Speaker Profiles

By default, transcription, speaker labeling, summaries, and action items run **100% in the cloud via the Antigravity CLI (`agy`)** (following [.agents/skills/process-soundcore-recordings/SKILL.md](.agents/skills/process-soundcore-recordings/SKILL.md)), avoiding local CPU-heavy ML inference.

### 1. Transcribe via Antigravity CLI (`agy`)

Sign in once with `agy login` (or launch `agy` interactively), then run:

```powershell
npm run transcribe:dry-run   # List queued recordings in 02_to_process/ without running
npm run transcribe           # Transcribe all recordings in 02_to_process/ via agy CLI
npm run transcribe:inbox     # Move & transcribe recordings directly from 01_inbox/
```

Manual / advanced options:
- Double-click [Transcribe Now.cmd](Transcribe%20Now.cmd) in the project root
- Process a single file: `.\scripts\transcribe_agy.ps1 -File "02_to_process\<file>.ogg"`
- Limit batch size or pick a model: `.\scripts\transcribe_agy.ps1 -Limit 2 -Effort low`
- Keep original audio in place: `.\scripts\transcribe_agy.ps1 -NoArchive`

Each run invokes `agy --mode accept-edits -p "..."` and logs to `.state/transcribe.log`, writing `04_transcripts/<stem>.transcript.json` + `<stem>.md`, `05_outputs/<stem>.summary.md`, and archiving finished audio to `03_processed/`.

### 2. Local People & Speaker Review UI

```powershell
node scripts/profiles_ui.mjs
```

Opens a local-only web app at `http://127.0.0.1:4321` where you can:
- Add, edit, search, and delete friends, colleagues, family, or yourself in `00_profiles/people.json`
- Manage a custom **Dictionary** (`00_profiles/dictionary.json`) of domain terms, acronyms, product names, and misheard-phrase replacements (used automatically during transcription and applicable retroactively to existing transcripts & summaries)
- Browse transcripts, summaries, and assign or rename speakers
- Select, edit, and export transcript **Action Items** directly to **Google Tasks**
- Fix individual misattributed transcript lines

### 3. Exporting Action Items to Google Tasks

You can select and export `action_items` from any transcript to Google Tasks via either the **Local Web Dashboard** (`Review & Transcripts` → **Action Items → Google Tasks**) or the **CLI**.

#### One-time Google Cloud OAuth setup

1. Open [Google Cloud Console](https://console.cloud.google.com/), create or select a project, and enable the **Google Tasks API** (**APIs & Services → Library**).
2. Under **Google Auth Platform → Branding / Audience** (or **APIs & Services → OAuth consent screen**), configure an **External** app in **Testing** mode and add your own Google email under **Test users**.
3. Under **Clients** (or **APIs & Services → Credentials**), create an **OAuth client ID** of type **Desktop app** *(Desktop app automatically allows local `127.0.0.1` loopback redirects on any port)*.
4. Either save the downloaded JSON file to `.state/google-tasks-credentials.json` (git-ignored), or copy `client_id` and `client_secret` into `.env` as `GOOGLE_TASKS_CLIENT_ID` and `GOOGLE_TASKS_CLIENT_SECRET`.

#### Connect & export

```powershell
npm run tasks:status   # Verify credentials & sign-in state
npm run tasks:auth     # Sign in once via browser (stores refresh token in .state/google-tasks-token.json)
npm run tasks:lists    # View your Google Task lists
npm run tasks:export   # Interactive selector: pick recording, action items, and target list
```

> **Note:** In personal **Testing** mode, Google shows a *"Google hasn't verified this app"* screen during sign-in (click **Continue** / **Advanced → Go to ...**) and expires refresh tokens after 7 days—simply re-run `npm run tasks:auth` or click **Connect Google Tasks** in the Dashboard when prompted.

Non-interactive CLI flags are also supported:

```powershell
node scripts/google_tasks.mjs export --recording "<stem>" --items 1,3,5 --list "My Tasks" --due 2026-12-31
node scripts/google_tasks.mjs export --recording "<stem>" --all --dry-run
```

In the Dashboard (`Open Dashboard.cmd` / `npm run profiles:ui`), open any transcribed recording in **Review & Transcripts** to connect Google Tasks, check/uncheck or edit action items, pick a task list and optional due date, and click **Export Selected to Google Tasks**. Already-exported items are tracked locally in `.state/google-tasks-exports.json` and marked with an `Exported` badge.

### 4. Optional: Local `sherpa-onnx` Voiceprint Diarization

Local CPU speaker diarization (`sherpa-onnx` `pyannote` + WeSpeaker ResNet-34) is **disabled by default** to avoid CPU heat, but remains available on demand:

```powershell
.\.venv\Scripts\python.exe scripts\speaker_profiles.py setup
.\.venv\Scripts\python.exe scripts\speaker_profiles.py diarize "02_to_process\<file>.ogg" --json
.\.venv\Scripts\python.exe scripts\speaker_profiles.py people list
.\.venv\Scripts\python.exe scripts\speaker_profiles.py assign --recording "<stem>" --speaker "SPEAKER_00" --person "Alex" --create
```
