import 'dotenv/config';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import readline from 'node:readline/promises';
import { execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const PROJECT_ROOT = path.resolve(__dirname, '..');

export const STATE_DIR = path.join(PROJECT_ROOT, '.state');
export const TRANSCRIPTS_DIR = path.join(PROJECT_ROOT, '04_transcripts');
export const DEFAULT_CREDENTIALS_PATH = path.join(STATE_DIR, 'google-tasks-credentials.json');
export const DEFAULT_TOKEN_PATH = path.join(STATE_DIR, 'google-tasks-token.json');
export const DEFAULT_EXPORTS_PATH = path.join(STATE_DIR, 'google-tasks-exports.json');

export const GOOGLE_TASKS_SCOPE = 'https://www.googleapis.com/auth/tasks';
const GOOGLE_AUTH_ENDPOINT = 'https://accounts.google.com/o/oauth2/v2/auth';
const GOOGLE_TOKEN_ENDPOINT = 'https://oauth2.googleapis.com/token';
const GOOGLE_TASKS_API_BASE = 'https://tasks.googleapis.com/tasks/v1';

function readJsonSafe(filePath, fallback = null) {
  try {
    if (!fs.existsSync(filePath)) return fallback;
    return JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch {
    return fallback;
  }
}

function writeJsonAtomic(filePath, data) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(data, null, 2) + '\n', 'utf8');
  fs.renameSync(tmpPath, filePath);
}

export function isSafeStem(stem) {
  return Boolean(stem && !stem.includes('/') && !stem.includes('\\') && !stem.includes('..'));
}

export function loadOAuthCredentials(env = process.env, defaultCredPath = DEFAULT_CREDENTIALS_PATH) {
  const customFile = env.GOOGLE_TASKS_CREDENTIALS_FILE
    ? path.resolve(PROJECT_ROOT, env.GOOGLE_TASKS_CREDENTIALS_FILE)
    : null;
  const candidateFiles = [customFile, defaultCredPath].filter(Boolean);

  for (const filePath of candidateFiles) {
    if (!fs.existsSync(filePath)) continue;
    const raw = readJsonSafe(filePath, null);
    if (!raw) continue;
    const cfg = raw.installed || raw.web || raw;
    if (cfg && cfg.client_id) {
      return {
        clientId: String(cfg.client_id).trim(),
        clientSecret: cfg.client_secret ? String(cfg.client_secret).trim() : '',
        source: path.relative(PROJECT_ROOT, filePath).replace(/\\/g, '/'),
      };
    }
  }

  const clientId = String(env.GOOGLE_TASKS_CLIENT_ID || '').trim();
  const clientSecret = String(env.GOOGLE_TASKS_CLIENT_SECRET || '').trim();
  if (clientId) {
    return {
      clientId,
      clientSecret,
      source: '.env',
    };
  }

  return null;
}

export function loadStoredToken(tokenPath = DEFAULT_TOKEN_PATH) {
  return readJsonSafe(tokenPath, null);
}

export function clearStoredToken(tokenPath = DEFAULT_TOKEN_PATH) {
  if (fs.existsSync(tokenPath)) {
    fs.unlinkSync(tokenPath);
    return true;
  }
  return false;
}

export function getAuthStatus(opts = {}) {
  const env = opts.env || process.env;
  const credPath = opts.credentialsPath || DEFAULT_CREDENTIALS_PATH;
  const tokenPath = opts.tokenPath || DEFAULT_TOKEN_PATH;
  const creds = loadOAuthCredentials(env, credPath);
  const token = loadStoredToken(tokenPath);
  const hasToken = Boolean(token && (token.refresh_token || token.access_token));
  return {
    configured: Boolean(creds),
    credentialSource: creds ? creds.source : null,
    authenticated: Boolean(creds && hasToken),
    hasRefreshToken: Boolean(token?.refresh_token),
    expiresAt: token?.expires_at || null,
    defaultList: String(env.GOOGLE_TASKS_DEFAULT_LIST || '').trim() || null,
    credentialsFileHint: '.state/google-tasks-credentials.json',
  };
}

function base64Url(buf) {
  return buf.toString('base64').replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function openInDefaultBrowser(url) {
  if (process.platform === 'win32') {
    execFile(
      'powershell.exe',
      ['-NoProfile', '-Command', `Start-Process '${url.replace(/'/g, "''")}'`],
      { windowsHide: true },
      () => {}
    );
  } else if (process.platform === 'darwin') {
    execFile('open', [url], () => {});
  } else {
    execFile('xdg-open', [url], () => {});
  }
}

export async function authenticateInteractive(opts = {}) {
  const env = opts.env || process.env;
  const tokenPath = opts.tokenPath || DEFAULT_TOKEN_PATH;
  const timeoutMs = opts.timeoutMs || 180_000;
  const openBrowser = opts.openBrowser !== false;
  const creds = loadOAuthCredentials(env, opts.credentialsPath || DEFAULT_CREDENTIALS_PATH);
  if (!creds) {
    throw new Error(
      'Google Tasks OAuth credentials are not configured. Set GOOGLE_TASKS_CLIENT_ID (and GOOGLE_TASKS_CLIENT_SECRET) in .env, or save your Google Cloud Desktop OAuth JSON to .state/google-tasks-credentials.json.'
    );
  }

  const stateParam = base64Url(crypto.randomBytes(24));
  const codeVerifier = base64Url(crypto.randomBytes(48));
  const codeChallenge = base64Url(crypto.createHash('sha256').update(codeVerifier).digest());
  const requestedPort = Number.parseInt(env.GOOGLE_TASKS_REDIRECT_PORT || '0', 10) || 0;

  return new Promise((resolve, reject) => {
    let settled = false;
    let timer = null;

    const finish = (err, value) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      try {
        server.close();
      } catch {}
      if (err) reject(err);
      else resolve(value);
    };

    const server = http.createServer(async (req, res) => {
      try {
        const addr = server.address();
        const port = typeof addr === 'object' && addr ? addr.port : requestedPort;
        const redirectUri = `http://127.0.0.1:${port}/oauth2callback`;
        const u = new URL(req.url || '/', `http://127.0.0.1:${port}`);
        if (u.pathname !== '/oauth2callback') {
          res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('Not found');
          return;
        }

        const error = u.searchParams.get('error');
        const returnedState = u.searchParams.get('state');
        const code = u.searchParams.get('code');

        if (error) {
          res.writeHead(400, { 'Content-Type': 'text/html; charset=utf-8' });
          res.end('<h2>Google Tasks sign-in was cancelled or denied.</h2><p>You can close this tab.</p>');
          finish(new Error(`Google OAuth error: ${error}`));
          return;
        }
        if (!code || returnedState !== stateParam) {
          res.writeHead(400, { 'Content-Type': 'text/html; charset=utf-8' });
          res.end('<h2>Invalid OAuth callback state.</h2><p>Please try again.</p>');
          finish(new Error('Invalid OAuth callback state or missing authorization code.'));
          return;
        }

        const tokenParams = new URLSearchParams({
          grant_type: 'authorization_code',
          code,
          client_id: creds.clientId,
          redirect_uri: redirectUri,
          code_verifier: codeVerifier,
        });
        if (creds.clientSecret) {
          tokenParams.set('client_secret', creds.clientSecret);
        }

        const tokenRes = await fetch(GOOGLE_TOKEN_ENDPOINT, {
          method: 'POST',
          headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
          body: tokenParams.toString(),
        });
        const tokenData = await tokenRes.json().catch(() => ({}));
        if (!tokenRes.ok || !tokenData.access_token) {
          const msg = tokenData.error_description || tokenData.error || `Token exchange failed (${tokenRes.status})`;
          res.writeHead(500, { 'Content-Type': 'text/html; charset=utf-8' });
          res.end(`<h2>Token exchange failed</h2><p>${msg}</p>`);
          finish(new Error(msg));
          return;
        }

        const existing = loadStoredToken(tokenPath) || {};
        const expiresIn = Number(tokenData.expires_in || 3600);
        const stored = {
          access_token: tokenData.access_token,
          refresh_token: tokenData.refresh_token || existing.refresh_token || null,
          token_type: tokenData.token_type || 'Bearer',
          scope: tokenData.scope || GOOGLE_TASKS_SCOPE,
          expires_at: new Date(Date.now() + Math.max(60, expiresIn - 60) * 1000).toISOString(),
          updated_at: new Date().toISOString(),
        };
        writeJsonAtomic(tokenPath, stored);

        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(
          '<!doctype html><html><body style="font-family:sans-serif;background:#0f172a;color:#e2e8f0;padding:32px;">' +
          '<h2>Google Tasks connected!</h2>' +
          '<p>You can close this window and return to Soundcore Work.</p>' +
          '</body></html>'
        );
        finish(null, { ok: true, authenticated: true, expiresAt: stored.expires_at });
      } catch (err) {
        try {
          res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end(`Authentication error: ${err.message}`);
        } catch {}
        finish(err);
      }
    });

    server.on('error', (err) => finish(err));
    server.listen(requestedPort, '127.0.0.1', () => {
      const addr = server.address();
      const port = typeof addr === 'object' && addr ? addr.port : requestedPort;
      const redirectUri = `http://127.0.0.1:${port}/oauth2callback`;
      const authUrl = new URL(GOOGLE_AUTH_ENDPOINT);
      authUrl.searchParams.set('client_id', creds.clientId);
      authUrl.searchParams.set('redirect_uri', redirectUri);
      authUrl.searchParams.set('response_type', 'code');
      authUrl.searchParams.set('scope', GOOGLE_TASKS_SCOPE);
      authUrl.searchParams.set('access_type', 'offline');
      authUrl.searchParams.set('prompt', 'consent');
      authUrl.searchParams.set('state', stateParam);
      authUrl.searchParams.set('code_challenge', codeChallenge);
      authUrl.searchParams.set('code_challenge_method', 'S256');

      if (typeof opts.onAuthUrl === 'function') {
        opts.onAuthUrl(authUrl.toString());
      }
      if (openBrowser) {
        openInDefaultBrowser(authUrl.toString());
      }

      timer = setTimeout(() => {
        finish(new Error('Google Tasks sign-in timed out. Please try again.'));
      }, timeoutMs);
    });
  });
}

export async function getValidAccessToken(opts = {}) {
  const env = opts.env || process.env;
  const tokenPath = opts.tokenPath || DEFAULT_TOKEN_PATH;
  const fetchImpl = opts.fetchImpl || fetch;
  const creds = loadOAuthCredentials(env, opts.credentialsPath || DEFAULT_CREDENTIALS_PATH);
  if (!creds) {
    throw new Error(
      'Google Tasks OAuth credentials are not configured. Set GOOGLE_TASKS_CLIENT_ID in .env or add .state/google-tasks-credentials.json.'
    );
  }
  const token = loadStoredToken(tokenPath);
  if (!token || (!token.access_token && !token.refresh_token)) {
    throw new Error('Not signed in to Google Tasks. Run "npm run tasks:auth" or click "Connect Google Tasks" in the dashboard.');
  }

  const expiresMs = token.expires_at ? Date.parse(token.expires_at) : 0;
  if (token.access_token && expiresMs > Date.now() + 30_000) {
    return token.access_token;
  }

  if (!token.refresh_token) {
    throw new Error('Google Tasks access token expired and no refresh token is stored. Please sign in again.');
  }

  const params = new URLSearchParams({
    grant_type: 'refresh_token',
    refresh_token: token.refresh_token,
    client_id: creds.clientId,
  });
  if (creds.clientSecret) {
    params.set('client_secret', creds.clientSecret);
  }

  const res = await fetchImpl(GOOGLE_TOKEN_ENDPOINT, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: params.toString(),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data.access_token) {
    const msg = data.error_description || data.error || `Token refresh failed (${res.status})`;
    throw new Error(`Google Tasks token refresh failed: ${msg}. Please reconnect Google Tasks.`);
  }

  const expiresIn = Number(data.expires_in || 3600);
  const updated = {
    ...token,
    access_token: data.access_token,
    refresh_token: data.refresh_token || token.refresh_token,
    expires_at: new Date(Date.now() + Math.max(60, expiresIn - 60) * 1000).toISOString(),
    updated_at: new Date().toISOString(),
  };
  writeJsonAtomic(tokenPath, updated);
  return updated.access_token;
}

async function googleTasksFetch(endpointPath, opts = {}) {
  const fetchImpl = opts.fetchImpl || fetch;
  const accessToken = opts.accessToken || (await getValidAccessToken(opts));
  const res = await fetchImpl(`${GOOGLE_TASKS_API_BASE}${endpointPath}`, {
    method: opts.method || 'GET',
    headers: {
      Authorization: `Bearer ${accessToken}`,
      'Content-Type': 'application/json',
    },
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = data?.error?.message || `Google Tasks API error (${res.status})`;
    throw new Error(msg);
  }
  return data;
}

export async function listTaskLists(opts = {}) {
  const data = await googleTasksFetch('/users/@me/lists?maxResults=100', opts);
  return (Array.isArray(data.items) ? data.items : []).map((l) => ({
    id: l.id,
    title: l.title || 'Untitled List',
    updated: l.updated || null,
  }));
}

export function formatDueRfc3339(dueInput) {
  const raw = String(dueInput || '').trim();
  if (!raw) return undefined;
  if (/^\d{4}-\d{2}-\d{2}$/.test(raw)) {
    return `${raw}T00:00:00.000Z`;
  }
  if (/^\d{4}-\d{2}-\d{2}T/.test(raw)) {
    return raw;
  }
  throw new Error(`Invalid due date "${raw}". Expected YYYY-MM-DD.`);
}

export function buildTaskPayload(item, context = {}) {
  const title = String(typeof item === 'string' ? item : item?.title || '').trim();
  if (!title) {
    throw new Error('Task title cannot be empty.');
  }
  const payload = { title };
  const noteParts = [];
  if (typeof item === 'object' && item?.notes) {
    noteParts.push(String(item.notes).trim());
  }
  if (context.includeContext !== false) {
    const metaLines = [];
    if (context.recordingTitle) metaLines.push(`Source: ${context.recordingTitle}`);
    if (context.recordedAt) metaLines.push(`Recorded: ${context.recordedAt}`);
    if (context.recordingStem) metaLines.push(`Recording ID: ${context.recordingStem}`);
    if (metaLines.length > 0) {
      noteParts.push(metaLines.join('\n'));
    }
  }
  const notes = noteParts.filter(Boolean).join('\n\n');
  if (notes) payload.notes = notes;

  const dueRaw = (typeof item === 'object' && item?.due !== undefined) ? item.due : context.due;
  const due = formatDueRfc3339(dueRaw);
  if (due) payload.due = due;

  return payload;
}

export function getExportHistory(stem = null, exportsPath = DEFAULT_EXPORTS_PATH) {
  const db = readJsonSafe(exportsPath, { version: 1, exports: {} });
  const all = db && typeof db.exports === 'object' && db.exports ? db.exports : {};
  if (stem) {
    return Array.isArray(all[stem]) ? all[stem] : [];
  }
  return all;
}

export function recordExports(stem, entries, exportsPath = DEFAULT_EXPORTS_PATH) {
  if (!stem || !Array.isArray(entries) || entries.length === 0) return [];
  const db = readJsonSafe(exportsPath, { version: 1, exports: {} });
  if (!db.exports || typeof db.exports !== 'object') db.exports = {};
  const existing = Array.isArray(db.exports[stem]) ? db.exports[stem] : [];
  db.exports[stem] = [...existing, ...entries];
  writeJsonAtomic(exportsPath, db);
  return db.exports[stem];
}

export async function exportActionItems({
  stem,
  items,
  taskListId = '@default',
  taskListTitle = '',
  due = '',
  includeContext = true,
  recordingTitle = '',
  recordedAt = '',
  dryRun = false,
  exportsPath = DEFAULT_EXPORTS_PATH,
  ...apiOpts
}) {
  if (!Array.isArray(items) || items.length === 0) {
    throw new Error('Select at least one action item to export.');
  }
  const listId = String(taskListId || '@default').trim() || '@default';
  const created = [];
  const historyEntries = [];
  const nowIso = new Date().toISOString();

  for (const item of items) {
    const originalText = String(typeof item === 'string' ? item : (item.originalText ?? item.title ?? '')).trim();
    const payload = buildTaskPayload(item, {
      includeContext,
      recordingTitle,
      recordedAt,
      recordingStem: stem,
      due,
    });

    if (dryRun) {
      created.push({ dryRun: true, taskListId: listId, payload });
      continue;
    }

    const res = await googleTasksFetch(`/lists/${encodeURIComponent(listId)}/tasks`, {
      ...apiOpts,
      method: 'POST',
      body: payload,
    });

    created.push({
      id: res.id,
      title: res.title || payload.title,
      notes: res.notes || payload.notes || '',
      due: res.due || payload.due || null,
      status: res.status || 'needsAction',
      webViewLink: res.webViewLink || null,
      taskListId: listId,
    });

    historyEntries.push({
      item_text: originalText || payload.title,
      title: res.title || payload.title,
      task_id: res.id || null,
      task_list_id: listId,
      task_list_title: taskListTitle || (listId === '@default' ? 'Default Task List' : listId),
      due: payload.due ? payload.due.slice(0, 10) : null,
      exported_at: nowIso,
    });
  }

  if (!dryRun && stem && historyEntries.length > 0) {
    recordExports(stem, historyEntries, exportsPath);
  }

  return {
    ok: true,
    dryRun,
    stem: stem || null,
    taskListId: listId,
    taskListTitle: taskListTitle || listId,
    exportedCount: created.length,
    tasks: created,
  };
}

export function parseSelectionInput(input, maxCount) {
  const raw = String(input || '').trim().toLowerCase();
  if (!raw || raw === 'none' || raw === 'q' || raw === 'quit') return [];
  if (raw === 'all' || raw === '*') {
    return Array.from({ length: maxCount }, (_, i) => i);
  }
  const indices = new Set();
  for (const part of raw.split(/[,\s]+/).filter(Boolean)) {
    const rangeMatch = /^(\d+)-(\d+)$/.exec(part);
    if (rangeMatch) {
      const start = Number.parseInt(rangeMatch[1], 10);
      const end = Number.parseInt(rangeMatch[2], 10);
      if (start < 1 || end < 1 || start > maxCount || end > maxCount || start > end) {
        throw new Error(`Invalid range "${part}". Valid numbers are 1-${maxCount}.`);
      }
      for (let n = start; n <= end; n++) indices.add(n - 1);
      continue;
    }
    if (!/^\d+$/.test(part)) {
      throw new Error(`Invalid selection "${part}". Use numbers like "1,3,5", ranges like "1-4", or "all".`);
    }
    const num = Number.parseInt(part, 10);
    if (num < 1 || num > maxCount) {
      throw new Error(`Selection ${num} out of range (1-${maxCount}).`);
    }
    indices.add(num - 1);
  }
  return Array.from(indices).sort((a, b) => a - b);
}

export function loadTranscriptRecordings(transcriptsDir = TRANSCRIPTS_DIR) {
  if (!fs.existsSync(transcriptsDir)) return [];
  const list = [];
  for (const file of fs.readdirSync(transcriptsDir)) {
    if (!file.endsWith('.transcript.json')) continue;
    const data = readJsonSafe(path.join(transcriptsDir, file), null);
    if (!data) continue;
    const stem = data.recording_stem || file.slice(0, -'.transcript.json'.length);
    const actionItems = Array.isArray(data.action_items)
      ? data.action_items.map((x) => String(x || '').trim()).filter(Boolean)
      : [];
    list.push({
      stem,
      title: data.title || stem,
      recorded_at: data.recorded_at || '',
      category: data.category || '',
      action_items: actionItems,
    });
  }
  list.sort((a, b) => (b.recorded_at || b.stem).localeCompare(a.recorded_at || a.stem));
  return list;
}

export function parseCliArgs(argv) {
  const args = [...argv];
  const command = args[0] && !args[0].startsWith('-') ? args.shift() : 'export';
  const opts = {
    command,
    recording: '',
    list: '',
    items: '',
    all: false,
    due: '',
    includeContext: true,
    dryRun: false,
    json: false,
    help: false,
  };

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--help' || a === '-h') opts.help = true;
    else if (a === '--all') opts.all = true;
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--json') opts.json = true;
    else if (a === '--no-context') opts.includeContext = false;
    else if (a === '--recording' || a === '-r') opts.recording = args[++i] || '';
    else if (a.startsWith('--recording=')) opts.recording = a.slice('--recording='.length);
    else if (a === '--list' || a === '-l') opts.list = args[++i] || '';
    else if (a.startsWith('--list=')) opts.list = a.slice('--list='.length);
    else if (a === '--items' || a === '-i') opts.items = args[++i] || '';
    else if (a.startsWith('--items=')) opts.items = a.slice('--items='.length);
    else if (a === '--due' || a === '-d') opts.due = args[++i] || '';
    else if (a.startsWith('--due=')) opts.due = a.slice('--due='.length);
    else throw new Error(`Unknown flag: ${a}`);
  }
  return opts;
}

function printHelp() {
  console.log(`Soundcore Work — Google Tasks Exporter

Usage:
  node scripts/google_tasks.mjs auth                   Sign in to Google Tasks via browser OAuth 2.0
  node scripts/google_tasks.mjs status [--json]        Check OAuth configuration & sign-in status
  node scripts/google_tasks.mjs logout                 Remove stored Google Tasks OAuth token
  node scripts/google_tasks.mjs lists [--json]         List available Google Task lists
  node scripts/google_tasks.mjs export [options]       Select & export transcript action items

Export options:
  --recording, -r <stem>     Recording stem from 04_transcripts/ (interactive picker if omitted)
  --list, -l <id-or-name>    Target Google Task list ID or exact title (interactive/default if omitted)
  --items, -i <1,3,5|1-4>    1-based action item indices to export
  --all                      Export all action items from the recording
  --due, -d <YYYY-MM-DD>     Optional due date for exported tasks
  --no-context               Omit recording title/date/ID from task notes
  --dry-run                  Preview tasks without calling the Google Tasks API
  --json                     Print machine-readable JSON output
`);
}

async function resolveTaskList(requestedList, taskLists) {
  const defaultName = requestedList || String(process.env.GOOGLE_TASKS_DEFAULT_LIST || '').trim();
  if (!defaultName) {
    return taskLists[0] || { id: '@default', title: 'Default Task List' };
  }
  const byId = taskLists.find((l) => l.id === defaultName);
  if (byId) return byId;
  const lower = defaultName.toLowerCase();
  const byTitle = taskLists.find((l) => l.title.toLowerCase() === lower);
  if (byTitle) return byTitle;
  throw new Error(
    `Google Task list "${defaultName}" not found. Available lists: ${taskLists.map((l) => l.title).join(', ')}`
  );
}

async function runCli() {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }

  if (opts.command === 'status') {
    const status = getAuthStatus();
    if (opts.json) {
      console.log(JSON.stringify(status, null, 2));
    } else {
      console.log(`Configured:    ${status.configured ? `yes (${status.credentialSource})` : 'no'}`);
      console.log(`Authenticated: ${status.authenticated ? 'yes' : 'no'}`);
      if (status.expiresAt) console.log(`Token expires: ${status.expiresAt}`);
      if (!status.configured) {
        console.log('\nSetup: Save a Google Cloud Desktop OAuth JSON to .state/google-tasks-credentials.json');
        console.log('       or set GOOGLE_TASKS_CLIENT_ID and GOOGLE_TASKS_CLIENT_SECRET in .env.');
      }
    }
    return;
  }

  if (opts.command === 'logout') {
    const removed = clearStoredToken();
    if (opts.json) console.log(JSON.stringify({ ok: true, removed }));
    else console.log(removed ? 'Signed out of Google Tasks.' : 'No stored Google Tasks token found.');
    return;
  }

  if (opts.command === 'auth' || opts.command === 'login') {
    const res = await authenticateInteractive({
      onAuthUrl: (url) => {
        if (!opts.json) {
          console.log('Opening Google sign-in in your default browser...');
          console.log(`If it does not open automatically, visit:\n${url}\n`);
        }
      },
    });
    if (opts.json) console.log(JSON.stringify(res, null, 2));
    else console.log('Google Tasks connected successfully!');
    return;
  }

  if (opts.command === 'lists') {
    const lists = await listTaskLists();
    if (opts.json) {
      console.log(JSON.stringify({ lists }, null, 2));
    } else {
      if (lists.length === 0) {
        console.log('No Google Task lists found.');
      } else {
        lists.forEach((l, idx) => console.log(`${idx + 1}. ${l.title} (${l.id})`));
      }
    }
    return;
  }

  if (opts.command !== 'export') {
    throw new Error(`Unknown command "${opts.command}". Run with --help for usage.`);
  }

  const recordings = loadTranscriptRecordings();
  const withActions = recordings.filter((r) => r.action_items.length > 0);
  if (withActions.length === 0) {
    throw new Error('No transcripts with action_items found in 04_transcripts/.');
  }

  const rl = process.stdin.isTTY ? readline.createInterface({ input: process.stdin, output: process.stdout }) : null;
  try {
    let target = null;
    if (opts.recording) {
      target = recordings.find((r) => r.stem === opts.recording || r.stem.includes(opts.recording));
      if (!target) throw new Error(`Transcript not found for "${opts.recording}".`);
      if (target.action_items.length === 0) {
        throw new Error(`Transcript "${target.stem}" has no action_items.`);
      }
    } else {
      if (!rl) throw new Error('Pass --recording <stem> when running non-interactively.');
      console.log('\nTranscripts with Action Items:');
      withActions.forEach((r, idx) => {
        console.log(`  ${idx + 1}. ${r.title} (${r.recorded_at || r.stem}) — ${r.action_items.length} action item(s)`);
      });
      const ans = await rl.question(`\nSelect recording [1-${withActions.length}] (default 1): `);
      const pick = ans.trim() ? Number.parseInt(ans.trim(), 10) : 1;
      if (Number.isNaN(pick) || pick < 1 || pick > withActions.length) {
        throw new Error('Invalid recording selection.');
      }
      target = withActions[pick - 1];
    }

    const history = getExportHistory(target.stem);
    const exportedSet = new Set(history.map((h) => h.item_text));

    let selectedIndices = [];
    if (opts.all) {
      selectedIndices = target.action_items.map((_, i) => i);
    } else if (opts.items) {
      selectedIndices = parseSelectionInput(opts.items, target.action_items.length);
    } else {
      if (!rl) throw new Error('Pass --all or --items <1,2,...> when running non-interactively.');
      console.log(`\nAction items in "${target.title}":`);
      target.action_items.forEach((item, idx) => {
        const badge = exportedSet.has(item) ? ' [already exported]' : '';
        console.log(`  ${idx + 1}. ${item}${badge}`);
      });
      const ans = await rl.question('\nSelect items to export (e.g. "1,3,5", "1-4", "all", or Enter to cancel): ');
      selectedIndices = parseSelectionInput(ans, target.action_items.length);
    }

    if (selectedIndices.length === 0) {
      if (opts.json) console.log(JSON.stringify({ ok: true, exportedCount: 0, tasks: [] }));
      else console.log('No items selected. Nothing exported.');
      return;
    }

    let chosenList = { id: '@default', title: 'Default Task List' };
    if (!opts.dryRun) {
      const lists = await listTaskLists();
      if (opts.list || !rl || lists.length <= 1) {
        chosenList = await resolveTaskList(opts.list, lists);
      } else {
        console.log('\nGoogle Task Lists:');
        lists.forEach((l, idx) => console.log(`  ${idx + 1}. ${l.title}`));
        const ans = await rl.question(`\nTarget task list [1-${lists.length}] (default 1): `);
        const pick = ans.trim() ? Number.parseInt(ans.trim(), 10) : 1;
        if (Number.isNaN(pick) || pick < 1 || pick > lists.length) {
          throw new Error('Invalid task list selection.');
        }
        chosenList = lists[pick - 1];
      }
    } else if (opts.list) {
      chosenList = { id: opts.list, title: opts.list };
    }

    const selectedItems = selectedIndices.map((i) => ({
      title: target.action_items[i],
      originalText: target.action_items[i],
    }));

    const result = await exportActionItems({
      stem: target.stem,
      items: selectedItems,
      taskListId: chosenList.id,
      taskListTitle: chosenList.title,
      due: opts.due,
      includeContext: opts.includeContext,
      recordingTitle: target.title,
      recordedAt: target.recorded_at,
      dryRun: opts.dryRun,
    });

    if (opts.json) {
      console.log(JSON.stringify(result, null, 2));
    } else if (opts.dryRun) {
      console.log(`\n[DRY-RUN] Would export ${result.exportedCount} task(s) to "${chosenList.title}":`);
      result.tasks.forEach((t, i) => {
        console.log(`  ${i + 1}. ${t.payload.title}${t.payload.due ? ` (due ${t.payload.due.slice(0, 10)})` : ''}`);
      });
    } else {
      console.log(`\nExported ${result.exportedCount} task(s) to Google Tasks ("${chosenList.title}"):`);
      result.tasks.forEach((t, i) => console.log(`  ${i + 1}. ${t.title}`));
    }
  } finally {
    if (rl) rl.close();
  }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename);
if (isMain) {
  runCli().catch((err) => {
    console.error(`Error: ${err.message}`);
    process.exit(1);
  });
}
