---
status: accepted
---

# Cloud-only Antigravity CLI transcription by default

Running local CPU-based ML inference (`sherpa-onnx` pyannote segmentation + WeSpeaker ResNet-34 embeddings, or local Whisper) caused sustained CPU overheating on long recordings. By default, transcription, speaker turn labeling, and summarization run 100% in the cloud via headless Antigravity CLI (`agy --mode accept-edits -p ...`) orchestrated by `scripts/transcribe_agy.ps1`, while local `sherpa-onnx` diarization in `scripts/speaker_profiles.py` is opt-in only.

## Considered Options

- **Local Whisper / faster-whisper + sherpa-onnx on CPU**: Zero API usage, but overheats CPU on multi-minute recordings.
- **Local sherpa-onnx diarization throttled to 1 thread + cloud transcription**: Reduces thermals, but still runs local CPU ML and slows down processing substantially.
- **Cloud-only `agy` CLI transcription + wrapper-managed post-processing (chosen)**: Zero local CPU ML load; `agy` only reads audio/profiles and writes `04_transcripts/<stem>.transcript.json` and `05_outputs/<stem>.summary.md`.

## Consequences

- `scripts/transcribe_agy.ps1` invokes `agy` with `--mode accept-edits` (not `--mode auto`, which requires Windows 11 24H2 + Aug 2026 sandboxing) and instructs `agy` not to run shell commands, which headless mode would otherwise auto-deny.
- The PowerShell wrapper itself verifies the JSON output, runs the pure-Python `rebuild-transcript` renderer (0% ML load), and moves finished audio to `03_processed/`.
- Voiceprint `score` and `preview_clip` fields are `null` in cloud-only mode while preserving full compatibility with `profiles_ui.mjs` and `speaker_profiles.py`.
