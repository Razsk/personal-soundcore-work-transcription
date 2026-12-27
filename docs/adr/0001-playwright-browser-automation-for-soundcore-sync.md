---
status: accepted
---

# Playwright browser automation for Soundcore Work cloud sync

Anker Soundcore Work does not offer a public API for exporting raw audio recordings. We use Playwright with a persistent Chromium user data directory (`.state/browser-profile/`) and an ID-keyed local manifest (`.state/sync-manifest.json`) in `scripts/sync_soundcore.mjs` to automate downloads from `https://ai.soundcore.com` into `01_inbox/`.

## Considered Options

- **Reverse-engineer undocumented private endpoints**: Fragile against auth/signing changes and requires replicating token refresh logic.
- **Manual web exports**: Defeats unattended daily syncing and risks duplicate downloads.
- **Playwright with persistent browser profile (chosen)**: Reuses normal interactive login (`npm run login`, including SSO/Apple/Amazon) and tracks recording IDs in `.state/sync-manifest.json` so moving files out of `01_inbox/` never triggers re-downloads.

## Consequences

- Browser session cookies and tokens stay strictly local inside `.state/browser-profile/` (ignored by Git).
- UI selector changes on `ai.soundcore.com` may occasionally require selector updates in `scripts/sync_soundcore.mjs`, mitigated by `npm run sync:headed` and `npm run sync:dry-run`.
