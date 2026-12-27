---
status: accepted
---

# Snapshot-diff auto-transcription after scheduled daily sync

The Windows Task Scheduler job (`SoundcoreWorkSync`, registered by `scripts/install_schedule.ps1`) runs `scripts/run_sync.ps1` daily at `09:00`. Rather than draining all files in `01_inbox/` or running a persistent file-watcher daemon, `run_sync.ps1` snapshots existing filenames in `01_inbox/` before sync and auto-transcribes only the newly arrived recordings via `scripts/transcribe_agy.ps1`.

## Considered Options

- **Transcribe everything in `01_inbox/` after every sync**: Would unexpectedly process older recordings intentionally left unqueued and burn quota on retries.
- **Always-on background watcher**: Adds idle background processes and complicates Windows startup/logging.
- **Daily scheduled sync + pre/post inbox snapshot diff (chosen)**: Triggers zero `agy` calls when nothing new arrived, preserves untouched older inbox files, and skips auto-transcription on `--dry-run`, `--login`, or `--no-transcribe`.

## Consequences

- Newly synced files are moved individually from `01_inbox/` to `02_to_process/` before invoking `transcribe_agy.ps1 -File ...`, so partial batch failures leave remaining recordings cleanly queued in `02_to_process/`.
