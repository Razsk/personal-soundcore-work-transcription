---
status: accepted
---

# Direct Google Tasks REST API (OAuth 2.0) for action-item export

Transcripts produced in `04_transcripts/<stem>.transcript.json` contain an `action_items` array. To let users selectively export those items to Google Tasks from both the local web dashboard (`scripts/profiles_ui.mjs`) and the CLI (`scripts/google_tasks.mjs`), we use the official Google Tasks REST API v1 (`https://tasks.googleapis.com/tasks/v1`) with local loopback OAuth 2.0 + PKCE (`S256`).

## Considered Options

- **Antigravity CLI (`agy`) Google Workspace plugins**: Antigravity currently provides plugins for Calendar, Gmail, Drive, Docs, Sheets, and Slides, but not Google Tasks.
- **Playwright browser automation against `tasks.google.com`**: Google aggressively blocks automated Chromium logins, making browser scraping fragile.
- **Google Apps Script Web App bridge**: Avoids Google Cloud Console setup, but requires manually maintaining a deployed Apps Script and custom webhook secret.
- **Direct Google Tasks REST API with Desktop OAuth 2.0 (chosen)**: Native Node.js `fetch` + loopback `http://127.0.0.1:<port>/oauth2callback` with zero extra runtime dependencies, full support for listing Task Lists and setting due dates, and reusable across both the Dashboard and CLI.

## Consequences

- Requires a one-time free Google Cloud Desktop OAuth 2.0 Client ID (`.state/google-tasks-credentials.json` or `.env`).
- OAuth tokens (`.state/google-tasks-token.json`) and export history (`.state/google-tasks-exports.json`) stay strictly local under git-ignored `.state/`, leaving the `04_transcripts/*.transcript.json` schema unchanged while still showing which items have already been exported.
