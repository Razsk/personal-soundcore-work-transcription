---
status: accepted
---

# File-based stage pipeline and canonical JSON transcript contract

Recordings move linearly through numbered stage directories (`01_inbox/` -> `02_to_process/` -> `03_processed/`), and each transcribed recording has a single canonical JSON document (`04_transcripts/<stem>.transcript.json`) from which `04_transcripts/<stem>.md` is deterministically rendered via `scripts/speaker_profiles.py rebuild-transcript`. We chose plain files over a local database (such as SQLite) so every stage is directly inspectable, portable, and shared across PowerShell, Node.js, Python, and AI agent skills without schema migrations or DB drivers.

## Consequences

- All scripts (`sync_soundcore.mjs`, `transcribe_agy.ps1`, `speaker_profiles.py`, `profiles_ui.mjs`) and `.agents/skills/process-soundcore-recordings/SKILL.md` couple only to the folder conventions and JSON schema.
- Renaming or assigning a speaker updates `04_transcripts/<stem>.transcript.json` and deterministically regenerates `04_transcripts/<stem>.md`, avoiding drift between machine and human-readable views.
- All personal data directories (`00_profiles/`, `01_inbox/`–`05_outputs/`, `.state/`) are excluded by `.gitignore` while `.gitkeep` placeholders preserve the directory contract in Git.
