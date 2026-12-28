import 'dotenv/config';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  getAuthStatus as getGoogleTasksStatus,
  authenticateInteractive as authenticateGoogleTasks,
  clearStoredToken as clearGoogleTasksToken,
  listTaskLists as listGoogleTaskLists,
  exportActionItems as exportGoogleTasks,
  getExportHistory as getGoogleTasksExportHistory,
} from './google_tasks.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

const VENV_PYTHON = path.join(PROJECT_ROOT, '.venv', 'Scripts', 'python.exe');
const SPEAKER_SCRIPT = path.join(PROJECT_ROOT, 'scripts', 'speaker_profiles.py');
const SYNC_SCRIPT = path.join(PROJECT_ROOT, 'scripts', 'sync_soundcore.mjs');
const TRANSCRIBE_SCRIPT = path.join(PROJECT_ROOT, 'scripts', 'transcribe_agy.ps1');
const MANIFEST_PATH = path.join(PROJECT_ROOT, '.state', 'sync-manifest.json');
const PEOPLE_JSON = path.join(PROJECT_ROOT, '00_profiles', 'people.json');
const DICTIONARY_JSON = path.join(PROJECT_ROOT, '00_profiles', 'dictionary.json');
const EMBEDDINGS_DIR = path.join(PROJECT_ROOT, '00_profiles', 'embeddings');
const DIARIZATION_DIR = path.join(PROJECT_ROOT, '.state', 'diarization');
const TRANSCRIPTS_DIR = path.join(PROJECT_ROOT, '04_transcripts');
const OUTPUTS_DIR = path.join(PROJECT_ROOT, '05_outputs');

const STAGE_DIRS = {
  inbox: '01_inbox',
  to_process: '02_to_process',
  processed: '03_processed',
};
const VALID_STAGE_FOLDERS = new Set(Object.values(STAGE_DIRS));

const ALLOWED_AUDIO_ROOTS = [
  path.join(PROJECT_ROOT, '00_profiles', 'samples'),
  path.join(PROJECT_ROOT, '00_profiles', 'unidentified'),
  path.join(PROJECT_ROOT, '01_inbox'),
  path.join(PROJECT_ROOT, '02_to_process'),
  path.join(PROJECT_ROOT, '03_processed'),
].map((p) => path.resolve(p).toLowerCase());

const MIME_BY_EXT = {
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
  '.mp3': 'audio/mpeg',
  '.m4a': 'audio/mp4',
};
const AUDIO_EXTS = new Set(Object.keys(MIME_BY_EXT));

let syncInProgress = false;
let transcribeInProgress = false;
let transcribingStem = null;
let googleAuthInProgress = false;

function parseCliArgs(argv) {
  let port = Number.parseInt(process.env.PROFILES_UI_PORT || '4321', 10);
  let openBrowser = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--port' || arg.startsWith('--port=')) {
      const val = arg.includes('=') ? arg.split('=')[1] : argv[++i];
      const n = Number.parseInt(val, 10);
      if (Number.isNaN(n) || n < 1 || n > 65535) {
        throw new Error(`Invalid --port: ${val}`);
      }
      port = n;
    } else if (arg === '--open') {
      openBrowser = true;
    }
  }
  return { port, openBrowser };
}

function sendJson(res, status, data) {
  const body = JSON.stringify(data);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readJsonBody(req, maxBytes = 40 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(new Error('Request payload too large.'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        resolve(raw ? JSON.parse(raw) : {});
      } catch (err) {
        reject(new Error(`Invalid JSON body: ${err.message}`));
      }
    });
    req.on('error', reject);
  });
}

function isSafeStem(stem) {
  return Boolean(stem && !stem.includes('/') && !stem.includes('\\') && !stem.includes('..'));
}

function runPython(args) {
  return new Promise((resolve, reject) => {
    execFile(
      VENV_PYTHON,
      [SPEAKER_SCRIPT, ...args, '--json'],
      { cwd: PROJECT_ROOT, maxBuffer: 25 * 1024 * 1024, windowsHide: true },
      (err, stdout, stderr) => {
        if (err) {
          let message = (stderr || stdout || err.message).trim();
          try {
            const parsed = JSON.parse(stderr);
            if (parsed.error) message = parsed.error;
          } catch {}
          reject(new Error(message));
          return;
        }
        try {
          resolve(JSON.parse(stdout));
        } catch {
          resolve({ raw: stdout.trim() });
        }
      }
    );
  });
}

function readJsonSafe(filePath, fallback = null) {
  try {
    if (!fs.existsSync(filePath)) return fallback;
    return JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch {
    return fallback;
  }
}

function inferTimestampFromStem(stem) {
  const m = String(stem || '').match(/^(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})/);
  return m ? `${m[1]} ${m[2]}:${m[3]}:${m[4]}` : '';
}

function findAudioInStages(stem) {
  for (const [stage, folder] of Object.entries(STAGE_DIRS)) {
    const dir = path.join(PROJECT_ROOT, folder);
    if (!fs.existsSync(dir)) continue;
    for (const file of fs.readdirSync(dir)) {
      const ext = path.extname(file).toLowerCase();
      if (!AUDIO_EXTS.has(ext)) continue;
      if (path.basename(file, ext) === stem) {
        return { stage, folder, filename: file, rel: `${folder}/${file}` };
      }
    }
  }
  return null;
}

function buildState() {
  const peopleDb = readJsonSafe(PEOPLE_JSON, {
    version: 1,
    thresholds: { auto_match: 0.62, suggest_match: 0.45 },
    people: [],
  });
  const peopleById = new Map();
  const people = (peopleDb.people || []).map((p) => {
    const emb = readJsonSafe(path.join(EMBEDDINGS_DIR, `${p.id}.json`), null);
    const samples = Array.isArray(p.samples) ? p.samples : [];
    const enriched = {
      ...p,
      has_embedding: Boolean(emb),
      sample_count: Math.max(samples.length, emb?.sample_count || 0),
    };
    peopleById.set(p.id, enriched);
    return enriched;
  });

  const recMap = new Map();
  const ensureRec = (stem) => {
    if (!recMap.has(stem)) {
      recMap.set(stem, {
        stem,
        stage: null,
        audio_rel: null,
        size_bytes: 0,
        title: '',
        category: '',
        tags: [],
        summary: '',
        key_topics: [],
        action_items_count: 0,
        language: '',
        recorded_at: inferTimestampFromStem(stem),
        duration_sec: 0,
        timestamp: '',
        has_diarization: false,
        has_transcript: false,
        has_summary: false,
        speakers: [],
        speaker_count: 0,
        unknown_count: 0,
        suggested_count: 0,
        searchable_text: '',
      });
    }
    return recMap.get(stem);
  };

  const pipeline = { inbox: 0, to_process: 0, processed: 0, transcripts: 0, summaries: 0 };

  // 1. Scan audio stage folders
  for (const [stage, folder] of Object.entries(STAGE_DIRS)) {
    const dir = path.join(PROJECT_ROOT, folder);
    if (!fs.existsSync(dir)) continue;
    for (const file of fs.readdirSync(dir)) {
      const ext = path.extname(file).toLowerCase();
      if (!AUDIO_EXTS.has(ext)) continue;
      const fullPath = path.join(dir, file);
      const stat = fs.statSync(fullPath);
      if (!stat.isFile()) continue;
      const stem = path.basename(file, ext);
      const rec = ensureRec(stem);
      rec.stage = stage;
      rec.audio_rel = `${folder}/${file}`;
      rec.size_bytes = stat.size;
      pipeline[stage]++;
    }
  }

  // 2. Scan diarizations
  const diarSpeakersByStem = new Map();
  if (fs.existsSync(DIARIZATION_DIR)) {
    for (const file of fs.readdirSync(DIARIZATION_DIR)) {
      if (!file.endsWith('.json')) continue;
      const d = readJsonSafe(path.join(DIARIZATION_DIR, file));
      if (!d) continue;
      const stem = d.recording_stem || file.slice(0, -5);
      const rec = ensureRec(stem);
      rec.has_diarization = true;
      if (d.duration_sec) rec.duration_sec = d.duration_sec;
      if (d.diarized_at && d.diarized_at > rec.timestamp) rec.timestamp = d.diarized_at;
      diarSpeakersByStem.set(stem, d.speakers || {});
    }
  }

  // 3. Scan transcripts
  const transcriptTextByStem = new Map();
  if (fs.existsSync(TRANSCRIPTS_DIR)) {
    for (const file of fs.readdirSync(TRANSCRIPTS_DIR)) {
      if (!file.endsWith('.transcript.json')) continue;
      const t = readJsonSafe(path.join(TRANSCRIPTS_DIR, file));
      if (!t) continue;
      pipeline.transcripts++;
      const stem = t.recording_stem || file.slice(0, -'.transcript.json'.length);
      const rec = ensureRec(stem);
      rec.has_transcript = true;
      rec.title = t.title || '';
      rec.category = t.category || '';
      rec.tags = Array.isArray(t.tags) ? t.tags : [];
      rec.summary = t.summary || '';
      rec.key_topics = Array.isArray(t.key_topics) ? t.key_topics : [];
      rec.action_items_count = Array.isArray(t.action_items)
        ? t.action_items.filter((x) => String(x || '').trim()).length
        : 0;
      rec.language = t.language || '';
      if (t.recorded_at) rec.recorded_at = t.recorded_at;
      if (t.duration_sec) rec.duration_sec = t.duration_sec;
      if (t.transcribed_at && t.transcribed_at > rec.timestamp) rec.timestamp = t.transcribed_at;
      const segText = Array.isArray(t.segments)
        ? t.segments.map((s) => s.text || '').join(' ')
        : '';
      transcriptTextByStem.set(stem, segText.slice(0, 12000));

      // Prefer latest person name from people.json
      const spkObj = t.speakers || {};
      const diarObj = diarSpeakersByStem.get(stem) || {};
      const keys = Object.keys({ ...diarObj, ...spkObj });
      rec.speakers = keys.map((k) => {
        const s = spkObj[k] || diarObj[k] || {};
        const pid = s.person_id || null;
        const p = pid ? peopleById.get(pid) : null;
        return {
          key: k,
          person_id: pid,
          name: (p && p.name) || s.display_name || s.name || k,
          status: s.status || 'unknown',
          score: typeof s.score === 'number' ? s.score : null,
        };
      });
    }
  }

  // Populate speakers for diarized-only items
  for (const [stem, diarObj] of diarSpeakersByStem.entries()) {
    const rec = ensureRec(stem);
    if (!rec.has_transcript) {
      rec.speakers = Object.entries(diarObj).map(([k, s]) => {
        const pid = s.person_id || null;
        const p = pid ? peopleById.get(pid) : null;
        return {
          key: k,
          person_id: pid,
          name: (p && p.name) || s.display_name || s.name || k,
          status: s.status || 'unknown',
          score: typeof s.score === 'number' ? s.score : null,
        };
      });
    }
  }

  // 4. Scan summaries in 05_outputs/
  if (fs.existsSync(OUTPUTS_DIR)) {
    for (const file of fs.readdirSync(OUTPUTS_DIR)) {
      if (!file.endsWith('.summary.md')) continue;
      pipeline.summaries++;
      const stem = file.slice(0, -'.summary.md'.length);
      const rec = ensureRec(stem);
      rec.has_summary = true;
    }
  }

  const categorySet = new Set();
  const recordings = Array.from(recMap.values()).map((rec) => {
    rec.speaker_count = rec.speakers.length;
    rec.unknown_count = rec.speakers.filter((s) => s.status === 'unknown').length;
    rec.suggested_count = rec.speakers.filter((s) => s.status === 'suggested').length;
    if (rec.category) categorySet.add(rec.category);
    const speakerNames = rec.speakers.map((s) => s.name).join(' ');
    const tText = transcriptTextByStem.get(rec.stem) || '';
    rec.searchable_text = [
      rec.stem,
      rec.title,
      rec.category,
      rec.tags.join(' '),
      rec.summary,
      rec.key_topics.join(' '),
      speakerNames,
      tText,
    ].join(' ').toLowerCase();
    return rec;
  });

  recordings.sort((a, b) => {
    const da = a.recorded_at || a.stem;
    const db = b.recorded_at || b.stem;
    return db.localeCompare(da);
  });

  const manifest = readJsonSafe(MANIFEST_PATH, { lastSyncAt: null });
  const dictDb = readJsonSafe(DICTIONARY_JSON, { version: 1, entries: [] });
  const dictionary = (Array.isArray(dictDb?.entries) ? dictDb.entries : [])
    .slice()
    .sort((a, b) => String(a.term || '').localeCompare(String(b.term || '')));

  return {
    thresholds: peopleDb.thresholds || { auto_match: 0.62, suggest_match: 0.45 },
    pipeline,
    categories: Array.from(categorySet).sort((a, b) => a.localeCompare(b)),
    people,
    dictionary,
    recordings,
    syncInProgress,
    transcribeInProgress,
    transcribingStem,
    googleTasks: getGoogleTasksStatus(),
    lastSyncAt: manifest?.lastSyncAt || null,
  };
}

function handleAudioRequest(req, res, relParam) {
  if (!relParam) {
    sendJson(res, 400, { error: 'Missing rel parameter.' });
    return;
  }
  const resolved = path.resolve(PROJECT_ROOT, relParam);
  const resolvedLower = resolved.toLowerCase();
  const allowed = ALLOWED_AUDIO_ROOTS.some(
    (root) => resolvedLower.startsWith(root + path.sep) || resolvedLower === root
  );
  if (!allowed) {
    sendJson(res, 403, { error: 'Audio path outside allowed directories.' });
    return;
  }
  const ext = path.extname(resolved).toLowerCase();
  const mime = MIME_BY_EXT[ext];
  if (!mime || !fs.existsSync(resolved)) {
    sendJson(res, 404, { error: 'Audio file not found.' });
    return;
  }

  const stat = fs.statSync(resolved);
  const total = stat.size;
  const range = req.headers.range;
  if (range) {
    const match = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (!match) {
      res.writeHead(416, { 'Content-Range': `bytes */${total}` });
      res.end();
      return;
    }
    const start = match[1] ? Number.parseInt(match[1], 10) : 0;
    const end = match[2] ? Math.min(total - 1, Number.parseInt(match[2], 10)) : total - 1;
    if (start > end || start >= total) {
      res.writeHead(416, { 'Content-Range': `bytes */${total}` });
      res.end();
      return;
    }
    res.writeHead(206, {
      'Content-Type': mime,
      'Content-Range': `bytes ${start}-${end}/${total}`,
      'Accept-Ranges': 'bytes',
      'Content-Length': end - start + 1,
      'Cache-Control': 'no-store',
    });
    fs.createReadStream(resolved, { start, end }).pipe(res);
  } else {
    res.writeHead(200, {
      'Content-Type': mime,
      'Content-Length': total,
      'Accept-Ranges': 'bytes',
      'Cache-Control': 'no-store',
    });
    fs.createReadStream(resolved).pipe(res);
  }
}

async function saveTempUploadedFile(filename, dataBase64) {
  const ext = path.extname(filename || '').toLowerCase();
  const safeExt = MIME_BY_EXT[ext] ? ext : '.wav';
  const buf = Buffer.from(dataBase64, 'base64');
  if (buf.length === 0) throw new Error('Uploaded audio file is empty.');
  const tmpPath = path.join(os.tmpdir(), `soundcore_upload_${Date.now()}_${Math.random().toString(16).slice(2)}${safeExt}`);
  fs.writeFileSync(tmpPath, buf);
  return tmpPath;
}

const HTML_PAGE = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Soundcore Work — Recordings Overview &amp; Speaker Profiles</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #172033;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-dark: #0284c7;
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --chip-bg: #0b1220;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 14px 24px;
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
  }
  header h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.01em;
  }
  .stats {
    display: flex;
    gap: 12px;
    font-size: 13px;
    color: var(--muted);
    align-items: center;
    flex-wrap: wrap;
  }
  .stats strong { color: var(--text); }
  nav.tabs {
    display: flex;
    gap: 6px;
    padding: 10px 24px 0;
    border-bottom: 1px solid var(--border);
    background: var(--panel-2);
    flex-wrap: wrap;
  }
  .tab {
    background: none;
    border: none;
    border-bottom: 2px solid transparent;
    color: var(--muted);
    padding: 10px 16px;
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
  }
  .tab.active {
    color: var(--accent);
    border-bottom-color: var(--accent);
  }
  main {
    max-width: 1320px;
    margin: 0 auto;
    padding: 20px 24px 56px;
  }
  .btn {
    background: var(--accent-dark);
    color: #fff;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }
  .btn:hover { background: var(--accent); color: #0f172a; }
  .btn:disabled { opacity: 0.6; cursor: wait; }
  .btn.secondary {
    background: var(--panel);
    color: var(--text);
    border-color: var(--border);
  }
  .btn.secondary:hover { border-color: var(--accent); color: var(--accent); }
  .btn.danger {
    background: transparent;
    color: var(--danger);
    border-color: #7f1d1d;
  }
  .btn.danger:hover { background: #7f1d1d; color: #fff; }
  input, select, textarea {
    background: var(--chip-bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 13px;
    font-family: inherit;
  }
  input:focus, select:focus, textarea:focus {
    outline: none;
    border-color: var(--accent);
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 14px;
  }
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    cursor: pointer;
    text-align: left;
    color: var(--text);
  }
  .kpi:hover, .kpi.active {
    border-color: var(--accent);
    background: #0c4a6e33;
  }
  .kpi-val {
    font-size: 24px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.1;
  }
  .kpi-lbl {
    font-size: 12px;
    color: var(--muted);
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-bottom: 16px;
  }
  .chip {
    background: var(--chip-bg);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 12px;
    cursor: pointer;
  }
  .chip.active {
    background: var(--accent-dark);
    color: #fff;
    border-color: var(--accent);
  }
  .tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    background: var(--chip-bg);
    border: 1px solid var(--border);
    color: #cbd5e1;
    font-size: 11px;
  }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .badge.self { background: #0c4a6e; color: #7dd3fc; }
  .badge.colleague { background: #1e3a8a; color: #93c5fd; }
  .badge.friend { background: #064e3b; color: #6ee7b7; }
  .badge.family { background: #581c87; color: #d8b4fe; }
  .badge.other { background: #334155; color: #cbd5e1; }
  .badge.matched, .badge.confirmed, .badge.processed { background: #064e3b; color: #6ee7b7; }
  .badge.suggested, .badge.to_process { background: #78350f; color: #fde68a; }
  .badge.unknown { background: #450a0a; color: #fca5a5; }
  .badge.inbox { background: #1e293b; color: #93c5fd; border: 1px solid #334155; }
  .badge.category { background: #0c4a6e; color: #7dd3fc; text-transform: none; letter-spacing: 0; }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
    gap: 14px;
  }
  .overview-card {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    margin-bottom: 0;
  }
  .overview-title {
    margin: 0 0 6px;
    font-size: 15px;
    font-weight: 600;
    word-break: break-word;
  }
  .person-head {
    display: flex;
    gap: 12px;
    align-items: center;
    margin-bottom: 10px;
  }
  .avatar {
    width: 40px;
    height: 40px;
    border-radius: 999px;
    background: #0ea5e933;
    border: 1px solid var(--accent);
    color: var(--accent);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 14px;
    flex-shrink: 0;
  }
  .person-meta {
    font-size: 12px;
    color: var(--muted);
    margin: 4px 0 8px;
  }
  audio {
    width: 100%;
    height: 34px;
    margin: 6px 0;
  }
  .review-layout {
    display: grid;
    grid-template-columns: 320px 1fr;
    gap: 16px;
  }
  @media (max-width: 860px) {
    .review-layout { grid-template-columns: 1fr; }
  }
  .rec-item {
    padding: 10px 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 8px;
    cursor: pointer;
    background: var(--panel-2);
  }
  .rec-item.active {
    border-color: var(--accent);
    background: #0c4a6e33;
  }
  .rec-title {
    font-size: 13px;
    font-weight: 600;
    word-break: break-word;
  }
  .rec-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 4px;
    display: flex;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .score-bar {
    height: 6px;
    background: var(--chip-bg);
    border-radius: 999px;
    overflow: hidden;
    margin: 6px 0;
  }
  .score-fill { height: 100%; background: var(--accent); }
  .form-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
    margin-bottom: 10px;
  }
  .form-field { display: flex; flex-direction: column; gap: 4px; }
  .form-field label { font-size: 12px; color: var(--muted); }
  .seg-row {
    display: grid;
    grid-template-columns: 62px 190px 1fr;
    gap: 10px;
    align-items: start;
    padding: 8px 0;
    border-bottom: 1px solid #33415566;
    font-size: 13px;
  }
  .md-body h1, .md-body h2, .md-body h3 { margin: 12px 0 6px; font-size: 15px; color: #f1f5f9; }
  .md-body h1 { font-size: 17px; }
  .md-body p { margin: 6px 0; font-size: 13px; }
  .md-body ul { margin: 6px 0; padding-left: 20px; font-size: 13px; }
  .md-body code { background: var(--chip-bg); padding: 1px 5px; border-radius: 4px; font-size: 12px; }
  .toast {
    position: fixed;
    bottom: 20px;
    right: 20px;
    background: var(--panel);
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 10px 16px;
    border-radius: 8px;
    font-size: 13px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.45);
    display: none;
    z-index: 999;
  }
  .toast.error { border-color: var(--danger); color: #fecaca; }
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.65);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 500;
    padding: 16px;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    max-width: 540px;
    width: 100%;
  }
  .muted { color: var(--muted); font-size: 13px; }
  .hidden { display: none !important; }
  .row-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
  .action-item-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid #33415566;
  }
  .action-item-row:last-child { border-bottom: none; }
  .action-item-row input[type="text"] { flex: 1; min-width: 180px; }
  .gtasks-setup-box {
    background: var(--chip-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 12px;
  }
  .gtasks-setup-box code { color: var(--accent); }
</style>
</head>
<body>
<header>
  <h1>Soundcore Work — Recordings Overview &amp; Speaker Profiles</h1>
  <div class="stats">
    <span>People: <strong id="statPeople">0</strong></span>
    <span>Voiceprints: <strong id="statVoiceprints">0</strong></span>
    <span>Dictionary: <strong id="statDictionary">0</strong></span>
    <span id="statLastSync" class="muted" style="font-size:12px;"></span>
    <button class="btn" id="btnSyncCloud">Sync Cloud Now</button>
    <button class="btn" id="btnProcessQueue">Process Queue</button>
    <button class="btn secondary" id="btnRescore">Re-score Unknowns</button>
  </div>
</header>
<nav class="tabs">
  <button class="tab active" data-tab="overview">Recordings Overview</button>
  <button class="tab" data-tab="review">Review &amp; Transcripts</button>
  <button class="tab" data-tab="people">People Directory</button>
  <button class="tab" data-tab="dictionary">Dictionary</button>
</nav>

<main>
  <section id="tab-overview">
    <div id="kpiStrip" class="kpi-strip"></div>
    <div class="toolbar">
      <input id="searchOverview" placeholder="Search titles, tags, summaries, speakers, transcripts..." style="min-width:300px;flex:1;">
      <select id="filterCategory"><option value="">All categories</option></select>
      <select id="filterSpeaker"><option value="">All speakers</option></select>
      <select id="filterStage">
        <option value="all">All stages</option>
        <option value="processed">Processed</option>
        <option value="to_process">To Process</option>
        <option value="inbox">Inbox</option>
        <option value="transcribed">Has Transcript</option>
        <option value="summarized">Has Summary</option>
      </select>
    </div>
    <div id="overviewGrid" class="grid"></div>
  </section>

  <section id="tab-review" class="hidden">
    <div class="review-layout">
      <div>
        <div class="card" style="padding:12px;">
          <h3 style="margin:0 0 10px;font-size:14px;">Recordings</h3>
          <div id="recordingsList"></div>
        </div>
      </div>
      <div id="recordingDetail">
        <div class="card muted">Select a recording on the left to listen, edit title/category/tags, read its summary, and assign or learn speaker voices.</div>
      </div>
    </div>
  </section>

  <section id="tab-people" class="hidden">
    <div class="card">
      <h3 style="margin:0 0 12px;font-size:15px;">Add Person</h3>
      <form id="addPersonForm">
        <div class="form-grid">
          <div class="form-field"><label>Name *</label><input name="name" required placeholder="e.g. Henrik Jensen"></div>
          <div class="form-field"><label>Relationship</label>
            <select name="relationship">
              <option value="colleague">colleague</option>
              <option value="friend">friend</option>
              <option value="self">self</option>
              <option value="family">family</option>
              <option value="other">other</option>
            </select>
          </div>
          <div class="form-field"><label>Role</label><input name="role" placeholder="e.g. Product Lead"></div>
          <div class="form-field"><label>Company</label><input name="company" placeholder="e.g. Nordisk"></div>
          <div class="form-field"><label>Aliases (comma-separated)</label><input name="aliases" placeholder="e.g. Henk, HJ"></div>
          <div class="form-field"><label>Initial Voice Sample (optional)</label><input name="sample" type="file" accept=".wav,.ogg,.mp3,.m4a"></div>
        </div>
        <div class="form-field" style="margin-bottom:10px;"><label>Notes</label><input name="notes" placeholder="Context about this person..."></div>
        <button class="btn" type="submit">Add Person</button>
      </form>
    </div>

    <div class="toolbar">
      <input id="searchPeople" placeholder="Search name, role, company, alias..." style="min-width:260px;">
      <div id="relFilters" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
    </div>

    <div id="peopleGrid" class="grid"></div>
  </section>

  <section id="tab-dictionary" class="hidden">
    <div class="card">
      <h3 style="margin:0 0 6px;font-size:15px;">Add Custom Dictionary Term</h3>
      <p class="muted" style="margin:0 0 12px;font-size:12px;">Terms saved here are loaded during transcription for accurate spelling and can also fix misheard phrases in existing transcripts &amp; summaries.</p>
      <form id="addDictForm">
        <div class="form-grid">
          <div class="form-field"><label>Correct Term *</label><input name="term" required placeholder="e.g. Soundcore Work, Antigravity, GDPR"></div>
          <div class="form-field"><label>Category</label>
            <select name="category">
              <option value="term">term</option>
              <option value="acronym">acronym</option>
              <option value="product">product</option>
              <option value="company">company</option>
              <option value="person">person</option>
              <option value="place">place</option>
              <option value="other">other</option>
            </select>
          </div>
          <div class="form-field"><label>Misheard / Aliases (comma-separated)</label><input name="aliases" placeholder="e.g. sound core work, soundcore werk"></div>
          <div class="form-field"><label>Pronunciation Hint (optional)</label><input name="pronunciation" placeholder="e.g. sound-kor"></div>
        </div>
        <div class="form-field" style="margin-bottom:10px;"><label>Notes / Context</label><input name="notes" placeholder="Context or definition to help transcription..."></div>
        <div class="row-actions" style="margin-bottom:12px;">
          <label style="display:flex;gap:6px;align-items:center;font-size:13px;">
            <input type="checkbox" name="caseSensitive"> Case-sensitive matching
          </label>
          <label style="display:flex;gap:6px;align-items:center;font-size:13px;">
            <input type="checkbox" name="applyNow"> Apply aliases to existing transcripts now
          </label>
        </div>
        <button class="btn" type="submit">Add Term</button>
      </form>
    </div>

    <div class="toolbar">
      <input id="searchDictionary" placeholder="Search term, alias, pronunciation, notes..." style="min-width:260px;flex:1;">
      <div id="dictFilters" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
      <button class="btn secondary" id="btnApplyDictAll">Apply Dictionary to All Transcripts</button>
    </div>

    <div id="dictionaryGrid" class="grid"></div>
  </section>
</main>

<div id="editModal" class="modal-backdrop">
  <div class="modal">
    <h3 style="margin:0 0 12px;font-size:16px;">Edit Person</h3>
    <form id="editPersonForm">
      <input type="hidden" name="id">
      <div class="form-grid">
        <div class="form-field"><label>Name *</label><input name="name" required></div>
        <div class="form-field"><label>Relationship</label>
          <select name="relationship">
            <option value="colleague">colleague</option>
            <option value="friend">friend</option>
            <option value="self">self</option>
            <option value="family">family</option>
            <option value="other">other</option>
          </select>
        </div>
        <div class="form-field"><label>Role</label><input name="role"></div>
        <div class="form-field"><label>Company</label><input name="company"></div>
      </div>
      <div class="form-field" style="margin-bottom:10px;"><label>Aliases (comma-separated)</label><input name="aliases"></div>
      <div class="form-field" style="margin-bottom:10px;"><label>Notes</label><textarea name="notes" rows="2"></textarea></div>
      <label style="display:flex;gap:8px;align-items:center;font-size:13px;margin-bottom:14px;">
        <input type="checkbox" name="propagate" checked> Update name in existing transcripts &amp; summaries
      </label>
      <div class="row-actions" style="justify-content:flex-end;">
        <button type="button" class="btn secondary" id="btnCancelEdit">Cancel</button>
        <button type="submit" class="btn">Save Changes</button>
      </div>
    </form>
  </div>
</div>

<div id="editDictModal" class="modal-backdrop">
  <div class="modal">
    <h3 style="margin:0 0 12px;font-size:16px;">Edit Dictionary Term</h3>
    <form id="editDictForm">
      <input type="hidden" name="id">
      <div class="form-grid">
        <div class="form-field"><label>Correct Term *</label><input name="term" required></div>
        <div class="form-field"><label>Category</label>
          <select name="category">
            <option value="term">term</option>
            <option value="acronym">acronym</option>
            <option value="product">product</option>
            <option value="company">company</option>
            <option value="person">person</option>
            <option value="place">place</option>
            <option value="other">other</option>
          </select>
        </div>
      </div>
      <div class="form-field" style="margin-bottom:10px;"><label>Misheard / Aliases (comma-separated)</label><input name="aliases"></div>
      <div class="form-field" style="margin-bottom:10px;"><label>Pronunciation Hint</label><input name="pronunciation"></div>
      <div class="form-field" style="margin-bottom:10px;"><label>Notes / Context</label><textarea name="notes" rows="2"></textarea></div>
      <div class="row-actions" style="margin-bottom:14px;">
        <label style="display:flex;gap:6px;align-items:center;font-size:13px;">
          <input type="checkbox" name="caseSensitive"> Case-sensitive matching
        </label>
        <label style="display:flex;gap:6px;align-items:center;font-size:13px;">
          <input type="checkbox" name="applyNow"> Apply aliases to existing transcripts now
        </label>
      </div>
      <div class="row-actions" style="justify-content:flex-end;">
        <button type="button" class="btn secondary" id="btnCancelEditDict">Cancel</button>
        <button type="submit" class="btn">Save Changes</button>
      </div>
    </form>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
const state = {
  data: { people: [], dictionary: [], recordings: [], categories: [], pipeline: {}, thresholds: {}, googleTasks: {} },
  relFilter: 'all',
  dictFilter: 'all',
  stageFilter: 'all',
  selectedStem: null,
  recordingDetail: null,
  googleTaskLists: null,
  selectedTaskListId: '',
};

function esc(str) {
  return String(str ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function renderSimpleMd(md) {
  const lines = esc(md || '').split(/\\r?\\n/);
  let out = [];
  let inList = false;
  const closeList = () => { if (inList) { out.push('</ul>'); inList = false; } };
  const inline = (s) => s
    .replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>')
    .replace(/\`([^\`]+)\`/g, '<code>$1</code>');

  for (const raw of lines) {
    const line = raw.trimEnd();
    if (/^###\\s+/.test(line)) { closeList(); out.push('<h3>' + inline(line.replace(/^###\\s+/, '')) + '</h3>'); }
    else if (/^##\\s+/.test(line)) { closeList(); out.push('<h2>' + inline(line.replace(/^##\\s+/, '')) + '</h2>'); }
    else if (/^#\\s+/.test(line)) { closeList(); out.push('<h1>' + inline(line.replace(/^#\\s+/, '')) + '</h1>'); }
    else if (/^[-*]\\s+/.test(line)) {
      if (!inList) { out.push('<ul>'); inList = true; }
      out.push('<li>' + inline(line.replace(/^[-*]\\s+/, '')) + '</li>');
    } else if (!line.trim()) {
      closeList();
    } else {
      closeList();
      out.push('<p>' + inline(line) + '</p>');
    }
  }
  closeList();
  return out.join('\\n');
}

function toast(msg, isError = false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'toast' + (isError ? ' error' : '');
  el.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 3500);
}

function fmtTime(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return String(m).padStart(2, '0') + ':' + String(r).padStart(2, '0');
}

function fmtSize(bytes) {
  if (!bytes) return '';
  if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  return Math.max(1, Math.round(bytes / 1024)) + ' KB';
}

function initials(name) {
  return String(name || '?').trim().split(/\\s+/).slice(0, 2).map((p) => p[0] || '').join('').toUpperCase() || '?';
}

function stageLabel(stage) {
  return stage === 'to_process' ? 'To Process' : stage === 'processed' ? 'Processed' : stage === 'inbox' ? 'Inbox' : 'Record';
}

async function api(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || ('Request failed: ' + res.status));
  return data;
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const s = String(reader.result || '');
      const idx = s.indexOf(',');
      resolve(idx >= 0 ? s.slice(idx + 1) : s);
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function switchTab(tab) {
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === tab));
  document.getElementById('tab-overview').classList.toggle('hidden', tab !== 'overview');
  document.getElementById('tab-review').classList.toggle('hidden', tab !== 'review');
  document.getElementById('tab-people').classList.toggle('hidden', tab !== 'people');
  document.getElementById('tab-dictionary').classList.toggle('hidden', tab !== 'dictionary');
}

async function loadState() {
  state.data = await api('/api/state');
  document.getElementById('statPeople').textContent = state.data.people.length;
  document.getElementById('statVoiceprints').textContent = state.data.people.filter((p) => p.has_embedding).length;
  document.getElementById('statDictionary').textContent = (state.data.dictionary || []).length;
  const syncBtn = document.getElementById('btnSyncCloud');
  syncBtn.disabled = Boolean(state.data.syncInProgress);
  syncBtn.textContent = state.data.syncInProgress ? 'Syncing...' : 'Sync Cloud Now';
  const procBtn = document.getElementById('btnProcessQueue');
  const queuedCount = state.data.pipeline?.to_process || 0;
  procBtn.disabled = Boolean(state.data.transcribeInProgress) || queuedCount === 0;
  procBtn.textContent = state.data.transcribeInProgress
    ? 'Processing...'
    : (queuedCount > 0 ? ('Process Queue (' + queuedCount + ')') : 'Process Queue');
  document.getElementById('statLastSync').textContent = state.data.lastSyncAt
    ? ('Last sync: ' + new Date(state.data.lastSyncAt).toLocaleString())
    : '';

  renderKpis();
  populateOverviewFilters();
  renderOverview();
  renderRelFilters();
  renderPeople();
  renderDictFilters();
  renderDictionary();
  renderRecordingsList();
  if (state.selectedStem) {
    await loadRecording(state.selectedStem, false);
  }
}

function renderKpis() {
  const p = state.data.pipeline || {};
  const items = [
    { key: 'all', label: 'All Recordings', val: state.data.recordings.length },
    { key: 'inbox', label: 'Inbox', val: p.inbox || 0 },
    { key: 'to_process', label: 'To Process', val: p.to_process || 0 },
    { key: 'processed', label: 'Processed', val: p.processed || 0 },
    { key: 'transcribed', label: 'Transcripts', val: p.transcripts || 0 },
    { key: 'summarized', label: 'Summaries', val: p.summaries || 0 },
  ];
  const host = document.getElementById('kpiStrip');
  host.innerHTML = items.map((i) =>
    '<button class="kpi ' + (state.stageFilter === i.key ? 'active' : '') + '" data-stage="' + i.key + '">' +
      '<div class="kpi-val">' + i.val + '</div>' +
      '<div class="kpi-lbl">' + i.label + '</div>' +
    '</button>'
  ).join('');
  host.querySelectorAll('.kpi').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.stageFilter = btn.dataset.stage;
      document.getElementById('filterStage').value = state.stageFilter;
      renderKpis();
      renderOverview();
    });
  });
}

function populateOverviewFilters() {
  const catSel = document.getElementById('filterCategory');
  const prevCat = catSel.value;
  catSel.innerHTML = '<option value="">All categories</option>' +
    (state.data.categories || []).map((c) => '<option value="' + esc(c) + '">' + esc(c) + '</option>').join('');
  catSel.value = prevCat;

  const spkSel = document.getElementById('filterSpeaker');
  const prevSpk = spkSel.value;
  const names = new Set();
  state.data.people.forEach((p) => names.add(p.name));
  state.data.recordings.forEach((r) => (r.speakers || []).forEach((s) => names.add(s.name)));
  spkSel.innerHTML = '<option value="">All speakers</option>' +
    Array.from(names).sort((a, b) => a.localeCompare(b))
      .map((n) => '<option value="' + esc(n) + '">' + esc(n) + '</option>').join('');
  spkSel.value = prevSpk;
}

function renderOverview() {
  const q = document.getElementById('searchOverview').value.trim().toLowerCase();
  const cat = document.getElementById('filterCategory').value;
  const spk = document.getElementById('filterSpeaker').value;
  const stage = state.stageFilter;

  const list = state.data.recordings.filter((r) => {
    if (stage === 'transcribed' && !r.has_transcript) return false;
    else if (stage === 'summarized' && !r.has_summary) return false;
    else if (['inbox', 'to_process', 'processed'].includes(stage) && r.stage !== stage) return false;
    if (cat && r.category !== cat) return false;
    if (spk && !(r.speakers || []).some((s) => s.name === spk)) return false;
    if (q && !(r.searchable_text || '').includes(q)) return false;
    return true;
  });

  const grid = document.getElementById('overviewGrid');
  if (list.length === 0) {
    grid.innerHTML = '<div class="card muted">No recordings match the current filter.</div>';
    return;
  }

  grid.innerHTML = list.map((r) => {
    const title = r.title || r.stem;
    const meta = [r.recorded_at || '', r.duration_sec ? fmtTime(r.duration_sec) : '', fmtSize(r.size_bytes), r.language ? r.language.toUpperCase() : '']
      .filter(Boolean).join(' · ');
    const speakerChips = (r.speakers || []).map((s) =>
      '<span class="badge ' + esc(s.status || 'unknown') + '">' + esc(s.name) + '</span>'
    ).join('');
    const tagChips = (r.tags || []).map((t) => '<span class="tag">' + esc(t) + '</span>').join('');
    const queueBtn = r.stage === 'inbox'
      ? '<button class="btn secondary btn-queue" data-stem="' + esc(r.stem) + '">Queue to Process</button>'
      : '';
    const isThisProcessing = state.data.transcribeInProgress && state.data.transcribingStem === r.stem;
    const processBtn = (r.stage === 'inbox' || r.stage === 'to_process')
      ? '<button class="btn btn-process-rec" data-stem="' + esc(r.stem) + '"' +
          (state.data.transcribeInProgress ? ' disabled' : '') + '>' +
          (isThisProcessing ? 'Processing...' : 'Process Now') + '</button>'
      : '';
    const openBtn = (r.has_diarization || r.has_transcript || r.has_summary || r.audio_rel)
      ? '<button class="btn secondary btn-open-rec" data-stem="' + esc(r.stem) + '">' + (r.has_transcript ? 'Open Review &amp; Transcript' : 'Inspect / Play') + '</button>'
      : '';

    return '<div class="card overview-card">' +
      '<div>' +
        '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:6px;">' +
          '<h3 class="overview-title">' + esc(title) + '</h3>' +
          '<span class="badge ' + esc(r.stage || 'inbox') + '">' + esc(stageLabel(r.stage)) + '</span>' +
        '</div>' +
        '<div class="muted" style="font-size:12px;margin-bottom:8px;">' + esc(meta) + '</div>' +
        '<div class="pill-row">' +
          (r.category ? '<span class="badge category">' + esc(r.category) + '</span>' : '') +
          (r.has_transcript ? '<span class="badge matched">Transcript</span>' : '') +
          (r.has_summary ? '<span class="badge matched">Summary</span>' : '') +
          (r.action_items_count > 0 ? '<span class="badge suggested">' + r.action_items_count + ' action item' + (r.action_items_count === 1 ? '' : 's') + '</span>' : '') +
        '</div>' +
        (r.summary ? '<p style="font-size:13px;margin:8px 0;color:#cbd5e1;">' + esc(r.summary) + '</p>' : '') +
        (tagChips ? '<div class="pill-row">' + tagChips + '</div>' : '') +
        (speakerChips ? '<div class="pill-row">' + speakerChips + '</div>' : '') +
      '</div>' +
      '<div class="row-actions">' + processBtn + openBtn + queueBtn + '</div>' +
    '</div>';
  }).join('');

  grid.querySelectorAll('.btn-open-rec').forEach((btn) => {
    btn.addEventListener('click', async () => {
      switchTab('review');
      await loadRecording(btn.dataset.stem, true);
    });
  });

  grid.querySelectorAll('.btn-process-rec').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const stem = btn.dataset.stem;
      btn.disabled = true;
      btn.textContent = 'Processing...';
      toast('Transcribing via Antigravity CLI (cloud-only)...');
      try {
        await api('/api/transcribe', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ stem }),
        });
        toast('Processed recording: ' + stem);
        await loadState();
      } catch (err) {
        toast(err.message, true);
        await loadState();
      }
    });
  });

  grid.querySelectorAll('.btn-queue').forEach((btn) => {
    btn.addEventListener('click', async () => {
      try {
        await api('/api/pipeline/move', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ stem: btn.dataset.stem, targetStage: '02_to_process' }),
        });
        toast('Moved to 02_to_process');
        await loadState();
      } catch (err) { toast(err.message, true); }
    });
  });
}

function renderRelFilters() {
  const cats = ['all', 'self', 'colleague', 'friend', 'family', 'other'];
  const el = document.getElementById('relFilters');
  el.innerHTML = cats.map((c) =>
    '<button class="chip ' + (state.relFilter === c ? 'active' : '') + '" data-rel="' + c + '">' + c + '</button>'
  ).join('');
  el.querySelectorAll('.chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.relFilter = btn.dataset.rel;
      renderRelFilters();
      renderPeople();
    });
  });
}

function renderPeople() {
  const q = document.getElementById('searchPeople').value.trim().toLowerCase();
  const list = state.data.people.filter((p) => {
    if (state.relFilter !== 'all' && p.relationship !== state.relFilter) return false;
    if (!q) return true;
    const hay = [p.name, p.role, p.company, p.notes, ...(p.aliases || [])].join(' ').toLowerCase();
    return hay.includes(q);
  });

  const grid = document.getElementById('peopleGrid');
  if (list.length === 0) {
    grid.innerHTML = '<div class="card muted">No people yet. Add yourself, friends, or colleagues above, or tag unknown voices in the Review tab.</div>';
    return;
  }

  grid.innerHTML = list.map((p) => {
    const roleCompany = [p.role, p.company].filter(Boolean).join(' @ ');
    const aliases = (p.aliases || []).join(', ');
    const samplePlayers = (p.samples || []).slice(-3).map((rel) =>
      '<audio controls preload="none" src="/api/audio?rel=' + encodeURIComponent(rel) + '"></audio>'
    ).join('');
    return '<div class="card" data-pid="' + esc(p.id) + '">' +
      '<div class="person-head">' +
        '<div class="avatar">' + esc(initials(p.name)) + '</div>' +
        '<div style="min-width:0;flex:1;">' +
          '<div style="font-weight:600;font-size:15px;">' + esc(p.name) + '</div>' +
          '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:3px;">' +
            '<span class="badge ' + esc(p.relationship) + '">' + esc(p.relationship) + '</span>' +
            '<span class="badge ' + (p.has_embedding ? 'matched' : 'unknown') + '">' +
              (p.has_embedding ? ('Voiceprint · ' + p.sample_count + ' clip' + (p.sample_count === 1 ? '' : 's')) : 'No voiceprint') +
            '</span>' +
          '</div>' +
        '</div>' +
      '</div>' +
      (roleCompany ? '<div class="person-meta">' + esc(roleCompany) + '</div>' : '') +
      (aliases ? '<div class="person-meta">Aliases: ' + esc(aliases) + '</div>' : '') +
      (p.notes ? '<div class="person-meta">' + esc(p.notes) + '</div>' : '') +
      samplePlayers +
      '<div class="row-actions">' +
        '<button class="btn secondary btn-edit" data-id="' + esc(p.id) + '">Edit</button>' +
        '<label class="btn secondary" style="cursor:pointer;">+ Voice Sample<input type="file" accept=".wav,.ogg,.mp3,.m4a" class="hidden upload-sample" data-id="' + esc(p.id) + '"></label>' +
        '<button class="btn danger btn-del" data-id="' + esc(p.id) + '" data-name="' + esc(p.name) + '">Delete</button>' +
      '</div>' +
    '</div>';
  }).join('');

  grid.querySelectorAll('.btn-edit').forEach((b) => b.addEventListener('click', () => openEditModal(b.dataset.id)));
  grid.querySelectorAll('.btn-del').forEach((b) => b.addEventListener('click', async () => {
    if (!confirm('Delete ' + b.dataset.name + ' and their voiceprint?')) return;
    try {
      await api('/api/people', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'delete', id: b.dataset.id }),
      });
      toast('Deleted ' + b.dataset.name);
      await loadState();
    } catch (err) { toast(err.message, true); }
  }));
  grid.querySelectorAll('.upload-sample').forEach((inp) => inp.addEventListener('change', async () => {
    const file = inp.files?.[0];
    if (!file) return;
    try {
      const b64 = await fileToBase64(file);
      await api('/api/people', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'enroll', id: inp.dataset.id, filename: file.name, dataBase64: b64 }),
      });
      toast('Enrolled voice sample from ' + file.name);
      await loadState();
    } catch (err) { toast(err.message, true); }
    inp.value = '';
  }));
}

function openEditModal(id) {
  const p = state.data.people.find((x) => x.id === id);
  if (!p) return;
  const f = document.getElementById('editPersonForm');
  f.id.value = p.id;
  f.name.value = p.name || '';
  f.relationship.value = p.relationship || 'other';
  f.role.value = p.role || '';
  f.company.value = p.company || '';
  f.aliases.value = (p.aliases || []).join(', ');
  f.notes.value = p.notes || '';
  f.propagate.checked = true;
  document.getElementById('editModal').classList.add('open');
}

function renderDictFilters() {
  const cats = ['all', 'term', 'acronym', 'product', 'company', 'person', 'place', 'other'];
  const el = document.getElementById('dictFilters');
  el.innerHTML = cats.map((c) =>
    '<button class="chip ' + (state.dictFilter === c ? 'active' : '') + '" data-cat="' + c + '">' + c + '</button>'
  ).join('');
  el.querySelectorAll('.chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.dictFilter = btn.dataset.cat;
      renderDictFilters();
      renderDictionary();
    });
  });
}

function renderDictionary() {
  const q = document.getElementById('searchDictionary').value.trim().toLowerCase();
  const entries = (state.data.dictionary || []).filter((e) => {
    if (state.dictFilter !== 'all' && e.category !== state.dictFilter) return false;
    if (!q) return true;
    const hay = [e.term, e.category, e.pronunciation, e.notes, ...(e.aliases || [])].join(' ').toLowerCase();
    return hay.includes(q);
  });

  const grid = document.getElementById('dictionaryGrid');
  if (entries.length === 0) {
    grid.innerHTML = '<div class="card muted">No dictionary terms yet. Add domain terms, acronyms, product names, or commonly misheard phrases above.</div>';
    return;
  }

  grid.innerHTML = entries.map((e) => {
    const aliasTags = (e.aliases || []).map((a) => '<span class="tag">' + esc(a) + '</span>').join('');
    const hasAliases = (e.aliases || []).length > 0;
    return '<div class="card" data-did="' + esc(e.id) + '">' +
      '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:6px;">' +
        '<div style="font-weight:600;font-size:15px;">' + esc(e.term) + '</div>' +
        '<div style="display:flex;gap:6px;flex-wrap:wrap;">' +
          '<span class="badge category">' + esc(e.category || 'term') + '</span>' +
          (e.case_sensitive ? '<span class="badge suggested">Case-sensitive</span>' : '') +
        '</div>' +
      '</div>' +
      (e.pronunciation ? '<div class="person-meta">Pronunciation: ' + esc(e.pronunciation) + '</div>' : '') +
      (hasAliases ? '<div class="person-meta" style="margin-bottom:4px;">Replaces:</div><div class="pill-row">' + aliasTags + '</div>' : '') +
      (e.notes ? '<div class="person-meta">' + esc(e.notes) + '</div>' : '') +
      '<div class="row-actions">' +
        '<button class="btn secondary btn-edit-dict" data-id="' + esc(e.id) + '">Edit</button>' +
        (hasAliases ? '<button class="btn secondary btn-apply-dict" data-id="' + esc(e.id) + '" data-term="' + esc(e.term) + '">Apply to Transcripts</button>' : '') +
        '<button class="btn danger btn-del-dict" data-id="' + esc(e.id) + '" data-term="' + esc(e.term) + '">Delete</button>' +
      '</div>' +
    '</div>';
  }).join('');

  grid.querySelectorAll('.btn-edit-dict').forEach((b) => b.addEventListener('click', () => openEditDictModal(b.dataset.id)));
  grid.querySelectorAll('.btn-apply-dict').forEach((b) => b.addEventListener('click', async () => {
    try {
      const res = await api('/api/dictionary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'apply', id: b.dataset.id }),
      });
      toast('Applied "' + b.dataset.term + '": ' + res.replacements + ' replacement(s) across ' + res.updated + ' recording(s).');
      await loadState();
    } catch (err) { toast(err.message, true); }
  }));
  grid.querySelectorAll('.btn-del-dict').forEach((b) => b.addEventListener('click', async () => {
    if (!confirm('Delete dictionary term "' + b.dataset.term + '"?')) return;
    try {
      await api('/api/dictionary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'delete', id: b.dataset.id }),
      });
      toast('Deleted "' + b.dataset.term + '"');
      await loadState();
    } catch (err) { toast(err.message, true); }
  }));
}

function openEditDictModal(id) {
  const e = (state.data.dictionary || []).find((x) => x.id === id);
  if (!e) return;
  const f = document.getElementById('editDictForm');
  f.id.value = e.id;
  f.term.value = e.term || '';
  f.category.value = e.category || 'term';
  f.aliases.value = (e.aliases || []).join(', ');
  f.pronunciation.value = e.pronunciation || '';
  f.notes.value = e.notes || '';
  f.caseSensitive.checked = Boolean(e.case_sensitive);
  f.applyNow.checked = false;
  document.getElementById('editDictModal').classList.add('open');
}

function renderRecordingsList() {
  const el = document.getElementById('recordingsList');
  if (state.data.recordings.length === 0) {
    el.innerHTML = '<div class="muted">No recordings yet.</div>';
    return;
  }
  el.innerHTML = state.data.recordings.map((r) => {
    const active = r.stem === state.selectedStem ? 'active' : '';
    const badges = [];
    if (r.category) badges.push('<span class="badge category">' + esc(r.category) + '</span>');
    if (r.unknown_count > 0) badges.push('<span class="badge unknown">' + r.unknown_count + ' unknown</span>');
    if (r.has_transcript) badges.push('<span class="badge matched">transcript</span>');
    return '<div class="rec-item ' + active + '" data-stem="' + esc(r.stem) + '">' +
      '<div class="rec-title">' + esc(r.title || r.stem) + '</div>' +
      '<div class="rec-sub"><span>' + esc(stageLabel(r.stage)) + (r.duration_sec ? (' · ' + fmtTime(r.duration_sec)) : '') + '</span><span>' + badges.join(' ') + '</span></div>' +
    '</div>';
  }).join('');
  el.querySelectorAll('.rec-item').forEach((item) => item.addEventListener('click', () => loadRecording(item.dataset.stem, true)));
}

async function ensureGoogleTaskLists(force = false) {
  const gt = state.data.googleTasks || {};
  if (!gt.authenticated) {
    state.googleTaskLists = null;
    return [];
  }
  if (!force && Array.isArray(state.googleTaskLists)) {
    return state.googleTaskLists;
  }
  try {
    const res = await api('/api/google-tasks/lists');
    state.googleTaskLists = Array.isArray(res.lists) ? res.lists : [];
    if (!state.selectedTaskListId && state.googleTaskLists.length > 0) {
      const defName = (gt.defaultList || '').toLowerCase();
      const match = defName
        ? state.googleTaskLists.find((l) => l.id === gt.defaultList || l.title.toLowerCase() === defName)
        : null;
      state.selectedTaskListId = (match || state.googleTaskLists[0]).id;
    }
    return state.googleTaskLists;
  } catch (err) {
    toast('Could not load Google Task lists: ' + err.message, true);
    return [];
  }
}

async function loadRecording(stem, updateList) {
  state.selectedStem = stem;
  if (updateList) renderRecordingsList();
  try {
    state.recordingDetail = await api('/api/recording/' + encodeURIComponent(stem));
    if (state.data.googleTasks?.authenticated && !Array.isArray(state.googleTaskLists)) {
      await ensureGoogleTaskLists(false);
    }
    renderRecordingDetail();
  } catch (err) {
    toast(err.message, true);
  }
}

function renderRecordingDetail() {
  const detail = state.recordingDetail;
  const host = document.getElementById('recordingDetail');
  if (!detail) return;
  const diar = detail.diarization;
  const trans = detail.transcript;
  const speakers = (trans && trans.speakers) || (diar && diar.speakers) || {};
  const diarSpeakers = (diar && diar.speakers) || {};
  const peopleOptions = state.data.people.map((p) =>
    '<option value="' + esc(p.id) + '">' + esc(p.name) + ' (' + esc(p.relationship) + ')</option>'
  ).join('');

  let html = '<div class="card">' +
    '<h2 style="margin:0 0 6px;font-size:16px;word-break:break-word;">' + esc((trans && trans.title) || detail.stem) + '</h2>' +
    '<div class="muted">Recording: ' + esc(detail.stem) +
    ((diar?.duration_sec ?? trans?.duration_sec) ? (' · Duration: ' + fmtTime(diar?.duration_sec ?? trans?.duration_sec)) : '') +
    (detail.audioRel ? (' · Audio: ' + esc(detail.audioRel)) : '') + '</div>' +
    (detail.audioRel ? '<audio controls preload="none" style="margin-top:10px;" src="/api/audio?rel=' + encodeURIComponent(detail.audioRel) + '"></audio>' : '') +
  '</div>';

  if (trans) {
    html += '<div class="card">' +
      '<h3 style="margin:0 0 10px;font-size:14px;">Overview Metadata</h3>' +
      '<form id="metaForm">' +
        '<div class="form-grid">' +
          '<div class="form-field"><label>Title</label><input name="title" value="' + esc(trans.title || '') + '"></div>' +
          '<div class="form-field"><label>Category</label><input name="category" value="' + esc(trans.category || '') + '" placeholder="e.g. Work Meeting, Personal / Discussion"></div>' +
          '<div class="form-field"><label>Tags (comma-separated)</label><input name="tags" value="' + esc((trans.tags || []).join(', ')) + '"></div>' +
        '</div>' +
        '<div class="form-field" style="margin-bottom:8px;"><label>Summary</label><textarea name="summary" rows="2">' + esc(trans.summary || '') + '</textarea></div>' +
        '<button class="btn" type="submit">Save Metadata</button>' +
      '</form>' +
    '</div>';
  }

  if (trans) {
    const actionItems = Array.isArray(trans.action_items) ? trans.action_items : [];
    const exportedList = Array.isArray(detail.exportedTasks) ? detail.exportedTasks : [];
    const exportedByText = new Map();
    exportedList.forEach((ex) => {
      if (ex && ex.item_text) exportedByText.set(ex.item_text, ex);
    });
    const gt = state.data.googleTasks || {};
    const taskLists = Array.isArray(state.googleTaskLists) ? state.googleTaskLists : [];
    const listOptions = taskLists.length > 0
      ? taskLists.map((l) =>
          '<option value="' + esc(l.id) + '" ' + (l.id === state.selectedTaskListId ? 'selected' : '') + '>' + esc(l.title) + '</option>'
        ).join('')
      : '<option value="@default">Default Task List</option>';

    const statusBadge = gt.authenticated
      ? '<span class="badge matched">Google Tasks Connected</span>'
      : (gt.configured
        ? '<span class="badge suggested">Not Signed In</span>'
        : '<span class="badge unknown">Setup Required</span>');

    const authButtons = gt.authenticated
      ? '<button type="button" class="btn secondary" id="btnGTasksRefreshLists">Refresh Lists</button>' +
        '<button type="button" class="btn danger" id="btnGTasksDisconnect">Disconnect</button>'
      : '<button type="button" class="btn" id="btnGTasksConnect"' + (gt.configured ? '' : ' disabled') + '>Connect Google Tasks</button>';

    const setupBox = !gt.configured
      ? '<div class="gtasks-setup-box">' +
          '<strong>One-time Google Tasks setup:</strong> Create a free Desktop OAuth 2.0 Client ID in Google Cloud Console (with Google Tasks API enabled), then either save the JSON to <code>.state/google-tasks-credentials.json</code> or set <code>GOOGLE_TASKS_CLIENT_ID</code> and <code>GOOGLE_TASKS_CLIENT_SECRET</code> in <code>.env</code> and restart the dashboard.' +
        '</div>'
      : '';

    const itemsRows = actionItems.length > 0
      ? actionItems.map((item, idx) => {
          const ex = exportedByText.get(item);
          const checked = ex ? '' : 'checked';
          const exBadge = ex
            ? '<span class="badge matched" title="Exported ' + esc(ex.exported_at || '') + '">Exported · ' + esc(ex.task_list_title || 'Tasks') + '</span>'
            : '';
          return '<div class="action-item-row" data-idx="' + idx + '">' +
            '<input type="checkbox" class="gtask-check" data-idx="' + idx + '" ' + checked + '>' +
            '<input type="text" class="gtask-title" data-idx="' + idx + '" data-orig="' + esc(item) + '" value="' + esc(item) + '">' +
            exBadge +
          '</div>';
        }).join('')
      : '<div class="muted" style="margin:6px 0;">No action items extracted for this recording yet. Add one below.</div>';

    html += '<div class="card" id="actionItemsCard">' +
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">' +
        '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">' +
          '<h3 style="margin:0;font-size:14px;color:var(--accent);">Action Items → Google Tasks</h3>' +
          statusBadge +
        '</div>' +
        '<div style="display:flex;gap:8px;flex-wrap:wrap;">' + authButtons + '</div>' +
      '</div>' +
      setupBox +
      '<div id="actionItemsList">' + itemsRows + '</div>' +
      '<div class="row-actions" style="margin-top:12px;">' +
        '<input id="newActionItemInput" placeholder="Add a custom action item..." style="flex:1;min-width:200px;">' +
        '<button type="button" class="btn secondary" id="btnAddActionItem">+ Add Item</button>' +
      '</div>' +
      (actionItems.length > 0
        ? '<div class="row-actions" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--border);">' +
            '<button type="button" class="btn secondary" id="btnSelectAllTasks">Select All</button>' +
            '<button type="button" class="btn secondary" id="btnSelectUnexportedTasks">Unexported Only</button>' +
            '<button type="button" class="btn secondary" id="btnClearTasks">Clear</button>' +
            '<select id="gtasksListSelect" title="Target Google Task List">' + listOptions + '</select>' +
            '<input type="date" id="gtasksDueDate" title="Optional due date">' +
            '<label style="display:flex;gap:6px;align-items:center;font-size:12px;color:var(--muted);">' +
              '<input type="checkbox" id="gtasksIncludeContext" checked> Include recording context' +
            '</label>' +
            '<button type="button" class="btn" id="btnExportGTasks"' + (gt.authenticated ? '' : ' disabled') + '>Export Selected to Google Tasks</button>' +
          '</div>'
        : '') +
    '</div>';
  }

  if (detail.summaryMarkdown) {
    html += '<div class="card md-body">' +
      '<h3 style="margin:0 0 8px;font-size:14px;color:var(--accent);">Summary (05_outputs)</h3>' +
      renderSimpleMd(detail.summaryMarkdown) +
    '</div>';
  }

  const spkKeys = Object.keys(speakers);
  if (spkKeys.length > 0) {
    html += '<h3 style="margin:16px 0 10px;font-size:14px;">Detected Speakers</h3>';
    html += spkKeys.map((key) => {
      const s = speakers[key];
      const ds = diarSpeakers[key] || {};
      const score = typeof s.score === 'number' ? Math.max(0, Math.min(1, s.score)) : (typeof ds.score === 'number' ? Math.max(0, Math.min(1, ds.score)) : null);
      const clip = s.preview_clip || ds.preview_clip;
      const speechSec = s.total_speech_sec || ds.total_speech_sec || 0;
      const segCnt = s.segment_count || ds.segment_count || 0;
      return '<div class="card spk-card" data-spk="' + esc(key) + '">' +
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">' +
          '<div><strong>' + esc(key) + '</strong> → <span>' + esc(s.display_name || s.name || key) + '</span></div>' +
          '<span class="badge ' + esc(s.status || 'unknown') + '">' + esc(s.status || 'unknown') +
            (score !== null ? ' · ' + Math.round(score * 100) + '%' : '') + '</span>' +
        '</div>' +
        (score !== null ? '<div class="score-bar"><div class="score-fill" style="width:' + Math.round(score * 100) + '%"></div></div>' : '') +
        '<div class="muted">' +
          (speechSec ? ('Speech: ' + fmtTime(speechSec) + ' · ' + segCnt + ' segment(s)') : '') +
          (s.suggested_name && s.status === 'suggested' ? (' · Suggested: ' + esc(s.suggested_name)) : '') +
        '</div>' +
        (clip ? '<audio controls preload="none" src="/api/audio?rel=' + encodeURIComponent(clip) + '"></audio>' : '<div class="muted" style="margin:6px 0;">No preview clip available.</div>') +
        '<div class="form-grid" style="margin-top:8px;">' +
          '<div class="form-field"><label>Assign existing person</label>' +
            '<select class="assign-existing">' +
              '<option value="">— Choose person —</option>' + peopleOptions +
            '</select>' +
          '</div>' +
          '<div class="form-field"><label>Or create new person</label><input class="assign-new-name" placeholder="New person name..."></div>' +
          '<div class="form-field"><label>Relationship</label>' +
            '<select class="assign-rel">' +
              '<option value="colleague">colleague</option>' +
              '<option value="friend">friend</option>' +
              '<option value="self">self</option>' +
              '<option value="family">family</option>' +
              '<option value="other">other</option>' +
            '</select>' +
          '</div>' +
          '<div class="form-field"><label>Role (optional)</label><input class="assign-role" placeholder="e.g. Designer"></div>' +
        '</div>' +
        '<div class="row-actions">' +
          '<label style="display:flex;gap:6px;align-items:center;font-size:12px;">' +
            '<input type="checkbox" class="assign-learn" checked> Learn voice from this clip' +
          '</label>' +
          '<button class="btn btn-assign">Assign</button>' +
        '</div>' +
      '</div>';
    }).join('');
  }

  if (trans && Array.isArray(trans.segments) && trans.segments.length > 0) {
    html += '<h3 style="margin:20px 0 10px;font-size:14px;">Interactive Transcript (Reassign individual lines)</h3><div class="card">';
    html += trans.segments.map((seg, idx) => {
      const currentSpk = speakers[seg.speaker] || {};
      const currentPid = currentSpk.person_id || '';
      const opts = state.data.people.map((p) =>
        '<option value="' + esc(p.id) + '" ' + (p.id === currentPid ? 'selected' : '') + '>' + esc(p.name) + '</option>'
      ).join('');
      const fallbackLabel = currentSpk.display_name || currentSpk.name || seg.speaker;
      return '<div class="seg-row">' +
        '<div class="muted">' + fmtTime(seg.start) + '</div>' +
        '<div><select class="seg-assign" data-idx="' + idx + '" style="width:100%;">' +
          (currentPid ? '' : '<option value="" selected>' + esc(fallbackLabel) + '</option>') +
          opts +
        '</select></div>' +
        '<div>' + esc(seg.text) + '</div>' +
      '</div>';
    }).join('');
    html += '</div>';
  }

  host.innerHTML = html;

  const metaForm = document.getElementById('metaForm');
  if (metaForm) {
    metaForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      try {
        await api('/api/recording/meta', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            recording: detail.stem,
            title: metaForm.title.value.trim(),
            category: metaForm.category.value.trim(),
            tags: metaForm.tags.value.trim(),
            summary: metaForm.summary.value.trim(),
          }),
        });
        toast('Saved metadata & rebuilt transcript Markdown');
        await loadState();
      } catch (err) { toast(err.message, true); }
    });
  }

  const btnConnect = document.getElementById('btnGTasksConnect');
  if (btnConnect) {
    btnConnect.addEventListener('click', async () => {
      btnConnect.disabled = true;
      btnConnect.textContent = 'Waiting for Google sign-in...';
      toast('Complete Google sign-in in the browser window that just opened.');
      try {
        await api('/api/google-tasks/auth', { method: 'POST' });
        state.googleTaskLists = null;
        toast('Google Tasks connected!');
        await loadState();
      } catch (err) {
        toast(err.message, true);
        await loadState();
      }
    });
  }

  const btnDisconnect = document.getElementById('btnGTasksDisconnect');
  if (btnDisconnect) {
    btnDisconnect.addEventListener('click', async () => {
      try {
        await api('/api/google-tasks/logout', { method: 'POST' });
        state.googleTaskLists = null;
        state.selectedTaskListId = '';
        toast('Disconnected Google Tasks.');
        await loadState();
      } catch (err) { toast(err.message, true); }
    });
  }

  const btnRefreshLists = document.getElementById('btnGTasksRefreshLists');
  if (btnRefreshLists) {
    btnRefreshLists.addEventListener('click', async () => {
      await ensureGoogleTaskLists(true);
      renderRecordingDetail();
      toast('Refreshed Google Task lists.');
    });
  }

  const listSel = document.getElementById('gtasksListSelect');
  if (listSel) {
    listSel.addEventListener('change', () => {
      state.selectedTaskListId = listSel.value;
    });
  }

  const btnSelectAll = document.getElementById('btnSelectAllTasks');
  if (btnSelectAll) {
    btnSelectAll.addEventListener('click', () => {
      host.querySelectorAll('.gtask-check').forEach((cb) => { cb.checked = true; });
    });
  }
  const btnSelectUnexported = document.getElementById('btnSelectUnexportedTasks');
  if (btnSelectUnexported) {
    btnSelectUnexported.addEventListener('click', () => {
      const exportedSet = new Set((detail.exportedTasks || []).map((x) => x.item_text));
      host.querySelectorAll('.action-item-row').forEach((row) => {
        const cb = row.querySelector('.gtask-check');
        const inp = row.querySelector('.gtask-title');
        if (cb && inp) cb.checked = !exportedSet.has(inp.dataset.orig);
      });
    });
  }
  const btnClearTasks = document.getElementById('btnClearTasks');
  if (btnClearTasks) {
    btnClearTasks.addEventListener('click', () => {
      host.querySelectorAll('.gtask-check').forEach((cb) => { cb.checked = false; });
    });
  }

  const btnAddActionItem = document.getElementById('btnAddActionItem');
  if (btnAddActionItem && trans) {
    btnAddActionItem.addEventListener('click', async () => {
      const inp = document.getElementById('newActionItemInput');
      const text = inp ? inp.value.trim() : '';
      if (!text) return;
      const updated = [...(Array.isArray(trans.action_items) ? trans.action_items : []), text];
      try {
        await api('/api/recording/action-items', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ recording: detail.stem, actionItems: updated }),
        });
        toast('Added action item.');
        await loadState();
      } catch (err) { toast(err.message, true); }
    });
  }

  const btnExportGTasks = document.getElementById('btnExportGTasks');
  if (btnExportGTasks) {
    btnExportGTasks.addEventListener('click', async () => {
      const selected = [];
      host.querySelectorAll('.action-item-row').forEach((row) => {
        const cb = row.querySelector('.gtask-check');
        const inp = row.querySelector('.gtask-title');
        if (cb && cb.checked && inp && inp.value.trim()) {
          selected.push({
            title: inp.value.trim(),
            originalText: inp.dataset.orig || inp.value.trim(),
          });
        }
      });
      if (selected.length === 0) {
        toast('Select at least one action item to export.', true);
        return;
      }
      const targetSel = document.getElementById('gtasksListSelect');
      const taskListId = targetSel ? targetSel.value : '@default';
      const taskListTitle = targetSel && targetSel.selectedOptions[0] ? targetSel.selectedOptions[0].textContent : '';
      const due = document.getElementById('gtasksDueDate')?.value || '';
      const includeContext = Boolean(document.getElementById('gtasksIncludeContext')?.checked);

      btnExportGTasks.disabled = true;
      btnExportGTasks.textContent = 'Exporting...';
      try {
        const res = await api('/api/google-tasks/export', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            recording: detail.stem,
            items: selected,
            taskListId,
            taskListTitle,
            due,
            includeContext,
          }),
        });
        toast('Exported ' + res.exportedCount + ' task(s) to Google Tasks (' + (res.taskListTitle || 'Tasks') + ').');
        await loadRecording(detail.stem, false);
      } catch (err) {
        toast(err.message, true);
        btnExportGTasks.disabled = false;
        btnExportGTasks.textContent = 'Export Selected to Google Tasks';
      }
    });
  }

  host.querySelectorAll('.spk-card').forEach((card) => {
    const spk = card.dataset.spk;
    const cur = speakers[spk] || {};
    if (cur.suggested_person_id) {
      const sel = card.querySelector('.assign-existing');
      if (sel) sel.value = cur.suggested_person_id;
    }
    card.querySelector('.btn-assign').addEventListener('click', async () => {
      const existing = card.querySelector('.assign-existing').value;
      const newName = card.querySelector('.assign-new-name').value.trim();
      const rel = card.querySelector('.assign-rel').value;
      const role = card.querySelector('.assign-role').value.trim();
      const learn = card.querySelector('.assign-learn').checked;
      const person = newName || existing;
      if (!person) {
        toast('Choose an existing person or enter a new name.', true);
        return;
      }
      try {
        await api('/api/assign', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            recording: detail.stem,
            speaker: spk,
            person,
            create: Boolean(newName),
            relationship: rel,
            role,
            enroll: learn,
          }),
        });
        toast('Assigned ' + spk + ' -> ' + person + (learn ? ' (voiceprint updated)' : ''));
        await loadState();
      } catch (err) { toast(err.message, true); }
    });
  });

  host.querySelectorAll('.seg-assign').forEach((sel) => {
    sel.addEventListener('change', async () => {
      if (!sel.value) return;
      try {
        await api('/api/reassign-segment', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            recording: detail.stem,
            segmentIndex: Number(sel.dataset.idx),
            person: sel.value,
          }),
        });
        toast('Updated segment speaker.');
        await loadRecording(detail.stem, false);
      } catch (err) { toast(err.message, true); }
    });
  });
}

document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

document.getElementById('searchOverview').addEventListener('input', renderOverview);
document.getElementById('filterCategory').addEventListener('change', renderOverview);
document.getElementById('filterSpeaker').addEventListener('change', renderOverview);
document.getElementById('filterStage').addEventListener('change', (e) => {
  state.stageFilter = e.target.value;
  renderKpis();
  renderOverview();
});
document.getElementById('searchPeople').addEventListener('input', renderPeople);
document.getElementById('searchDictionary').addEventListener('input', renderDictionary);

document.getElementById('addDictForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = e.target;
  try {
    const payload = {
      action: 'add',
      term: f.term.value.trim(),
      category: f.category.value,
      aliases: f.aliases.value.trim(),
      pronunciation: f.pronunciation.value.trim(),
      notes: f.notes.value.trim(),
      caseSensitive: f.caseSensitive.checked,
      apply: f.applyNow.checked,
    };
    const res = await api('/api/dictionary', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    f.reset();
    const extra = res.applied ? (' (' + res.applied.replacements + ' replacement(s) applied)') : '';
    toast('Added "' + payload.term + '"' + extra);
    await loadState();
  } catch (err) { toast(err.message, true); }
});

document.getElementById('editDictForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = e.target;
  try {
    const res = await api('/api/dictionary', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'update',
        id: f.id.value,
        term: f.term.value.trim(),
        category: f.category.value,
        aliases: f.aliases.value.trim(),
        pronunciation: f.pronunciation.value.trim(),
        notes: f.notes.value.trim(),
        caseSensitive: f.caseSensitive.checked,
        apply: f.applyNow.checked,
      }),
    });
    document.getElementById('editDictModal').classList.remove('open');
    const extra = res.applied ? (' (' + res.applied.replacements + ' replacement(s) applied)') : '';
    toast('Updated dictionary term' + extra);
    await loadState();
  } catch (err) { toast(err.message, true); }
});

document.getElementById('btnCancelEditDict').addEventListener('click', () => {
  document.getElementById('editDictModal').classList.remove('open');
});

document.getElementById('btnApplyDictAll').addEventListener('click', async () => {
  try {
    const res = await api('/api/dictionary', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'apply' }),
    });
    toast('Checked ' + res.checked + ' transcript(s): ' + res.replacements + ' replacement(s) in ' + res.updated + ' recording(s).');
    await loadState();
  } catch (err) { toast(err.message, true); }
});

document.getElementById('addPersonForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = e.target;
  try {
    const payload = {
      action: 'add',
      name: f.name.value.trim(),
      relationship: f.relationship.value,
      role: f.role.value.trim(),
      company: f.company.value.trim(),
      aliases: f.aliases.value.trim(),
      notes: f.notes.value.trim(),
    };
    const file = f.sample.files?.[0];
    if (file) {
      payload.sampleFilename = file.name;
      payload.sampleBase64 = await fileToBase64(file);
    }
    await api('/api/people', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    f.reset();
    toast('Added ' + payload.name);
    await loadState();
  } catch (err) { toast(err.message, true); }
});

document.getElementById('editPersonForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = e.target;
  try {
    await api('/api/people', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'update',
        id: f.id.value,
        name: f.name.value.trim(),
        relationship: f.relationship.value,
        role: f.role.value.trim(),
        company: f.company.value.trim(),
        aliases: f.aliases.value.trim(),
        notes: f.notes.value.trim(),
        propagate: f.propagate.checked,
      }),
    });
    document.getElementById('editModal').classList.remove('open');
    toast('Updated profile');
    await loadState();
  } catch (err) { toast(err.message, true); }
});

document.getElementById('btnCancelEdit').addEventListener('click', () => {
  document.getElementById('editModal').classList.remove('open');
});

document.getElementById('btnSyncCloud').addEventListener('click', async () => {
  const btn = document.getElementById('btnSyncCloud');
  btn.disabled = true;
  btn.textContent = 'Syncing...';
  try {
    const res = await api('/api/sync', { method: 'POST' });
    toast('Sync complete: ' + res.downloaded + ' new, ' + res.skipped + ' skipped' + (res.failed ? (', ' + res.failed + ' failed') : '') + '.');
    await loadState();
  } catch (err) {
    toast(err.message, true);
    btn.disabled = false;
    btn.textContent = 'Sync Cloud Now';
  }
});

document.getElementById('btnProcessQueue').addEventListener('click', async () => {
  const btn = document.getElementById('btnProcessQueue');
  btn.disabled = true;
  btn.textContent = 'Processing...';
  toast('Processing queued recordings via Antigravity CLI...');
  try {
    const res = await api('/api/transcribe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    toast('Processing complete: ' + res.completed + ' transcribed' + (res.failed ? (', ' + res.failed + ' failed') : '') + '.');
    await loadState();
  } catch (err) {
    toast(err.message, true);
    await loadState();
  }
});

document.getElementById('btnRescore').addEventListener('click', async () => {
  try {
    const res = await api('/api/rescore', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    toast('Re-scored ' + res.checked + ' recording(s); updated ' + res.updated + '.');
    await loadState();
  } catch (err) { toast(err.message, true); }
});

loadState().catch((err) => toast(err.message, true));
</script>
</body>
</html>
`;

const { port: initialPort, openBrowser } = parseCliArgs(process.argv.slice(2));
let activePort = initialPort;

const server = http.createServer(async (req, res) => {
  try {
    const u = new URL(req.url || '/', `http://127.0.0.1:${activePort}`);
    const pathname = u.pathname;

    if (req.method === 'GET' && pathname === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(HTML_PAGE);
      return;
    }

    if (req.method === 'GET' && pathname === '/api/state') {
      sendJson(res, 200, buildState());
      return;
    }

    if (req.method === 'GET' && pathname.startsWith('/api/recording/')) {
      const stem = decodeURIComponent(pathname.slice('/api/recording/'.length));
      if (!isSafeStem(stem)) {
        sendJson(res, 400, { error: 'Invalid recording stem.' });
        return;
      }
      const diarization = readJsonSafe(path.join(DIARIZATION_DIR, `${stem}.json`), null);
      const transcript = readJsonSafe(path.join(TRANSCRIPTS_DIR, `${stem}.transcript.json`), null);
      const summaryPath = path.join(OUTPUTS_DIR, `${stem}.summary.md`);
      const summaryMarkdown = fs.existsSync(summaryPath) ? fs.readFileSync(summaryPath, 'utf8') : null;
      const audioInfo = findAudioInStages(stem);
      if (!diarization && !transcript && !summaryMarkdown && !audioInfo) {
        sendJson(res, 404, { error: 'Recording not found.' });
        return;
      }
      sendJson(res, 200, {
        stem,
        diarization,
        transcript,
        summaryMarkdown,
        exportedTasks: getGoogleTasksExportHistory(stem),
        audioRel: audioInfo ? audioInfo.rel : null,
        stage: audioInfo ? audioInfo.stage : null,
      });
      return;
    }

    if (req.method === 'GET' && pathname === '/api/audio') {
      handleAudioRequest(req, res, u.searchParams.get('rel'));
      return;
    }

    if (req.method === 'POST' && pathname === '/api/recording/meta') {
      const body = await readJsonBody(req);
      const args = ['update-meta', '--recording', String(body.recording || '')];
      if (body.title !== undefined) args.push('--title', String(body.title));
      if (body.category !== undefined) args.push('--category', String(body.category));
      if (body.tags !== undefined) args.push('--tags', String(body.tags));
      if (body.summary !== undefined) args.push('--summary', String(body.summary));
      sendJson(res, 200, await runPython(args));
      return;
    }

    if (req.method === 'POST' && pathname === '/api/recording/action-items') {
      const body = await readJsonBody(req);
      const stem = String(body.recording || '').trim();
      if (!isSafeStem(stem)) {
        sendJson(res, 400, { error: 'Invalid recording stem.' });
        return;
      }
      if (!Array.isArray(body.actionItems)) {
        sendJson(res, 400, { error: 'actionItems must be an array of strings.' });
        return;
      }
      const tPath = path.join(TRANSCRIPTS_DIR, `${stem}.transcript.json`);
      const transcript = readJsonSafe(tPath, null);
      if (!transcript) {
        sendJson(res, 404, { error: 'Transcript not found.' });
        return;
      }
      transcript.action_items = body.actionItems.map((x) => String(x || '').trim()).filter(Boolean);
      const tmpPath = `${tPath}.${process.pid}.${Date.now()}.tmp`;
      fs.writeFileSync(tmpPath, JSON.stringify(transcript, null, 2) + '\n', 'utf8');
      fs.renameSync(tmpPath, tPath);
      if (fs.existsSync(VENV_PYTHON)) {
        await runPython(['rebuild-transcript', stem]).catch(() => {});
      }
      sendJson(res, 200, { ok: true, stem, action_items: transcript.action_items });
      return;
    }

    if (req.method === 'GET' && pathname === '/api/google-tasks/status') {
      sendJson(res, 200, getGoogleTasksStatus());
      return;
    }

    if (req.method === 'GET' && pathname === '/api/google-tasks/lists') {
      const lists = await listGoogleTaskLists();
      sendJson(res, 200, { lists });
      return;
    }

    if (req.method === 'POST' && pathname === '/api/google-tasks/auth') {
      if (googleAuthInProgress) {
        sendJson(res, 409, { error: 'Google Tasks sign-in is already in progress.' });
        return;
      }
      googleAuthInProgress = true;
      try {
        const result = await authenticateGoogleTasks();
        sendJson(res, 200, result);
      } finally {
        googleAuthInProgress = false;
      }
      return;
    }

    if (req.method === 'POST' && pathname === '/api/google-tasks/logout') {
      const removed = clearGoogleTasksToken();
      sendJson(res, 200, { ok: true, removed });
      return;
    }

    if (req.method === 'POST' && pathname === '/api/google-tasks/export') {
      const body = await readJsonBody(req);
      const stem = String(body.recording || '').trim();
      if (!isSafeStem(stem)) {
        sendJson(res, 400, { error: 'Invalid recording stem.' });
        return;
      }
      const transcript = readJsonSafe(path.join(TRANSCRIPTS_DIR, `${stem}.transcript.json`), null);
      const result = await exportGoogleTasks({
        stem,
        items: body.items,
        taskListId: body.taskListId || '@default',
        taskListTitle: body.taskListTitle || '',
        due: body.due || '',
        includeContext: body.includeContext !== false,
        recordingTitle: transcript?.title || stem,
        recordedAt: transcript?.recorded_at || '',
        dryRun: Boolean(body.dryRun),
      });
      sendJson(res, 200, {
        ...result,
        exportedTasks: getGoogleTasksExportHistory(stem),
      });
      return;
    }

    if (req.method === 'POST' && pathname === '/api/pipeline/move') {
      const body = await readJsonBody(req);
      const stem = String(body.stem || '');
      const targetStage = String(body.targetStage || '');
      if (!isSafeStem(stem)) {
        sendJson(res, 400, { error: 'Invalid recording stem.' });
        return;
      }
      if (!VALID_STAGE_FOLDERS.has(targetStage)) {
        sendJson(res, 400, { error: 'Invalid target stage folder.' });
        return;
      }
      const found = findAudioInStages(stem);
      if (!found) {
        sendJson(res, 404, { error: 'Audio file not found in pipeline folders.' });
        return;
      }
      const srcPath = path.join(PROJECT_ROOT, found.rel);
      const dstPath = path.join(PROJECT_ROOT, targetStage, found.filename);
      if (srcPath !== dstPath) {
        fs.mkdirSync(path.dirname(dstPath), { recursive: true });
        fs.renameSync(srcPath, dstPath);
      }
      sendJson(res, 200, { ok: true, stem, from: found.folder, to: targetStage, rel: `${targetStage}/${found.filename}` });
      return;
    }

    if (req.method === 'POST' && pathname === '/api/people') {
      const body = await readJsonBody(req);
      let tmpFile = null;
      try {
        if (body.action === 'add') {
          const args = ['people', 'add', '--name', String(body.name || '')];
          if (body.relationship) args.push('--relationship', String(body.relationship));
          if (body.role) args.push('--role', String(body.role));
          if (body.company) args.push('--company', String(body.company));
          if (body.aliases) args.push('--aliases', String(body.aliases));
          if (body.notes) args.push('--notes', String(body.notes));
          if (body.sampleBase64) {
            tmpFile = await saveTempUploadedFile(body.sampleFilename, body.sampleBase64);
            args.push('--sample', tmpFile);
          }
          sendJson(res, 200, await runPython(args));
        } else if (body.action === 'update') {
          const args = ['people', 'update', String(body.id || '')];
          if (body.name !== undefined) args.push('--name', String(body.name));
          if (body.relationship !== undefined) args.push('--relationship', String(body.relationship));
          if (body.role !== undefined) args.push('--role', String(body.role));
          if (body.company !== undefined) args.push('--company', String(body.company));
          if (body.aliases !== undefined) args.push('--aliases', String(body.aliases));
          if (body.notes !== undefined) args.push('--notes', String(body.notes));
          if (body.propagate) args.push('--propagate');
          sendJson(res, 200, await runPython(args));
        } else if (body.action === 'delete') {
          sendJson(res, 200, await runPython(['people', 'delete', String(body.id || '')]));
        } else if (body.action === 'enroll') {
          if (!body.dataBase64) {
            sendJson(res, 400, { error: 'Missing dataBase64.' });
            return;
          }
          tmpFile = await saveTempUploadedFile(body.filename, body.dataBase64);
          sendJson(res, 200, await runPython(['enroll', '--person', String(body.id || ''), '--audio', tmpFile]));
        } else {
          sendJson(res, 400, { error: `Unknown action: ${body.action}` });
        }
      } finally {
        if (tmpFile && fs.existsSync(tmpFile)) {
          fs.unlinkSync(tmpFile);
        }
      }
      return;
    }

    if (req.method === 'POST' && pathname === '/api/dictionary') {
      const body = await readJsonBody(req);
      if (body.action === 'add') {
        const args = ['dictionary', 'add', '--term', String(body.term || '')];
        if (body.category) args.push('--category', String(body.category));
        if (body.aliases) args.push('--aliases', String(body.aliases));
        if (body.pronunciation) args.push('--pronunciation', String(body.pronunciation));
        if (body.notes) args.push('--notes', String(body.notes));
        if (body.caseSensitive) args.push('--case-sensitive');
        if (body.apply) args.push('--apply');
        sendJson(res, 200, await runPython(args));
      } else if (body.action === 'update') {
        const args = ['dictionary', 'update', String(body.id || '')];
        if (body.term !== undefined) args.push('--term', String(body.term));
        if (body.category !== undefined) args.push('--category', String(body.category));
        if (body.aliases !== undefined) args.push('--aliases', String(body.aliases));
        if (body.pronunciation !== undefined) args.push('--pronunciation', String(body.pronunciation));
        if (body.notes !== undefined) args.push('--notes', String(body.notes));
        if (body.caseSensitive !== undefined) args.push('--case-sensitive', body.caseSensitive ? 'true' : 'false');
        if (body.apply) args.push('--apply');
        sendJson(res, 200, await runPython(args));
      } else if (body.action === 'delete') {
        sendJson(res, 200, await runPython(['dictionary', 'delete', String(body.id || '')]));
      } else if (body.action === 'apply') {
        const args = ['dictionary', 'apply'];
        if (body.recording) args.push('--recording', String(body.recording));
        if (body.id) args.push('--entry', String(body.id));
        sendJson(res, 200, await runPython(args));
      } else {
        sendJson(res, 400, { error: `Unknown dictionary action: ${body.action}` });
      }
      return;
    }

    if (req.method === 'POST' && pathname === '/api/assign') {
      const body = await readJsonBody(req);
      const args = [
        'assign',
        '--recording', String(body.recording || ''),
        '--speaker', String(body.speaker || ''),
        '--person', String(body.person || ''),
      ];
      if (body.create) args.push('--create');
      if (body.relationship) args.push('--relationship', String(body.relationship));
      if (body.role) args.push('--role', String(body.role));
      if (body.company) args.push('--company', String(body.company));
      if (body.notes) args.push('--notes', String(body.notes));
      if (body.enroll === false) args.push('--no-enroll');
      sendJson(res, 200, await runPython(args));
      return;
    }

    if (req.method === 'POST' && pathname === '/api/reassign-segment') {
      const body = await readJsonBody(req);
      const args = [
        'reassign-segment',
        '--recording', String(body.recording || ''),
        '--segment-index', String(body.segmentIndex ?? ''),
        '--person', String(body.person || ''),
      ];
      if (body.create) args.push('--create');
      sendJson(res, 200, await runPython(args));
      return;
    }

    if (req.method === 'POST' && pathname === '/api/sync') {
      if (syncInProgress) {
        sendJson(res, 409, { error: 'Cloud sync is already running.' });
        return;
      }
      syncInProgress = true;
      try {
        const result = await new Promise((resolve, reject) => {
          execFile(
            process.execPath,
            [SYNC_SCRIPT],
            { cwd: PROJECT_ROOT, maxBuffer: 10 * 1024 * 1024, windowsHide: true, timeout: 600_000 },
            (err, stdout, stderr) => {
              const output = (stdout || '').trim();
              if (err) {
                reject(new Error((stderr || output || err.message).trim()));
                return;
              }
              const m = output.match(/Summary:\s*found=(\d+),\s*downloaded=(\d+),\s*skipped=(\d+),\s*failed=(\d+)/);
              resolve({
                ok: true,
                found: m ? Number(m[1]) : 0,
                downloaded: m ? Number(m[2]) : 0,
                skipped: m ? Number(m[3]) : 0,
                failed: m ? Number(m[4]) : 0,
                output,
              });
            }
          );
        });
        sendJson(res, 200, result);
      } finally {
        syncInProgress = false;
      }
      return;
    }

    if (req.method === 'POST' && pathname === '/api/transcribe') {
      if (transcribeInProgress) {
        sendJson(res, 409, { error: 'Transcription is already running.' });
        return;
      }
      if (!fs.existsSync(TRANSCRIBE_SCRIPT)) {
        sendJson(res, 500, { error: 'scripts/transcribe_agy.ps1 not found.' });
        return;
      }
      const body = await readJsonBody(req);
      const stem = body.stem ? String(body.stem).trim() : '';
      const psArgs = [
        '-NoProfile',
        '-ExecutionPolicy',
        'Bypass',
        '-File',
        TRANSCRIBE_SCRIPT,
      ];

      if (stem) {
        if (!isSafeStem(stem)) {
          sendJson(res, 400, { error: 'Invalid recording stem.' });
          return;
        }
        const found = findAudioInStages(stem);
        if (!found) {
          sendJson(res, 404, { error: `Audio file not found for "${stem}".` });
          return;
        }
        let targetRel = found.rel;
        if (found.stage === 'inbox') {
          const srcPath = path.join(PROJECT_ROOT, found.rel);
          const dstDir = path.join(PROJECT_ROOT, STAGE_DIRS.to_process);
          fs.mkdirSync(dstDir, { recursive: true });
          const dstPath = path.join(dstDir, found.filename);
          fs.renameSync(srcPath, dstPath);
          targetRel = `${STAGE_DIRS.to_process}/${found.filename}`;
        }
        psArgs.push('-File', targetRel);
      }

      transcribeInProgress = true;
      transcribingStem = stem || null;
      try {
        const result = await new Promise((resolve, reject) => {
          execFile(
            'powershell.exe',
            psArgs,
            { cwd: PROJECT_ROOT, maxBuffer: 10 * 1024 * 1024, windowsHide: true, timeout: 1_800_000 },
            (err, stdout, stderr) => {
              const output = (stdout || '').trim();
              if (err) {
                reject(new Error((stderr || output || err.message).trim()));
                return;
              }
              const batchMatch = output.match(/Transcription batch finished \(failed:\s*(\d+)\s*\/\s*(\d+)\)/);
              const failed = batchMatch ? Number(batchMatch[1]) : 0;
              const total = batchMatch ? Number(batchMatch[2]) : (stem ? 1 : 0);
              resolve({
                ok: true,
                stem: stem || null,
                total,
                completed: Math.max(0, total - failed),
                failed,
                output,
              });
            }
          );
        });
        sendJson(res, 200, result);
      } finally {
        transcribeInProgress = false;
        transcribingStem = null;
      }
      return;
    }

    if (req.method === 'POST' && pathname === '/api/rescore') {
      const body = await readJsonBody(req);
      const args = ['rescore'];
      if (body.recording) args.push('--recording', String(body.recording));
      sendJson(res, 200, await runPython(args));
      return;
    }

    sendJson(res, 404, { error: 'Not found.' });
  } catch (err) {
    sendJson(res, 500, { error: err.message });
  }
});

function openInDefaultBrowser(url) {
  if (process.platform === 'win32') {
    execFile('powershell.exe', ['-NoProfile', '-Command', `Start-Process '${url}'`], { windowsHide: true }, () => {});
  }
}

function listenWithFallback(startPort, maxTries = 20) {
  const tryPort = (candidate, attempt) => {
    const onError = (err) => {
      server.removeListener('listening', onListening);
      if (err && err.code === 'EADDRINUSE' && attempt + 1 < maxTries && candidate < 65535) {
        console.log(`Port ${candidate} is in use; trying ${candidate + 1}...`);
        tryPort(candidate + 1, attempt + 1);
      } else {
        console.error(`Failed to start server on port ${candidate}: ${err.message}`);
        process.exit(1);
      }
    };
    const onListening = () => {
      server.removeListener('error', onError);
      activePort = candidate;
      const url = `http://127.0.0.1:${activePort}`;
      console.log(`Soundcore Work People & Speaker Review UI listening at ${url}`);
      if (openBrowser) openInDefaultBrowser(url);
    };
    server.once('error', onError);
    server.once('listening', onListening);
    server.listen(candidate, '127.0.0.1');
  };
  tryPort(startPort, 0);
}

listenWithFallback(initialPort);
