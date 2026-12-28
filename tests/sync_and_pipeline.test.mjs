import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  parseBoolEnv,
  parseArgs,
  parseMetaText,
  sanitizeSegment,
  buildFilename,
} from '../scripts/sync_soundcore.mjs';
import {
  parseSelectionInput,
  formatDueRfc3339,
  buildTaskPayload,
  loadOAuthCredentials,
  exportActionItems,
  getExportHistory,
  parseCliArgs as parseTasksCliArgs,
} from '../scripts/google_tasks.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

test('parseBoolEnv parses truthy, falsy, and default values', () => {
  assert.equal(parseBoolEnv(undefined, true), true);
  assert.equal(parseBoolEnv('', false), false);
  assert.equal(parseBoolEnv('true', false), true);
  assert.equal(parseBoolEnv('YES', false), true);
  assert.equal(parseBoolEnv('1', false), true);
  assert.equal(parseBoolEnv('false', true), false);
  assert.equal(parseBoolEnv('0', true), false);
  assert.equal(parseBoolEnv('off', true), false);
  assert.equal(parseBoolEnv('unexpected', true), true);
});

test('parseArgs parses flags cleanly', () => {
  const opts = parseArgs([
    '--dry-run',
    '--format',
    'mp3',
    '--limit',
    '5',
    '--headed',
    '--force',
    '--full',
    '--inbox',
    'custom_inbox',
  ]);
  assert.equal(opts.dryRun, true);
  assert.equal(opts.format, 'mp3');
  assert.equal(opts.limit, 5);
  assert.equal(opts.headless, false);
  assert.equal(opts.force, true);
  assert.equal(opts.full, true);
  assert.equal(opts.inboxPath, path.resolve(PROJECT_ROOT, 'custom_inbox'));
});

test('parseMetaText extracts pipe-separated timestamp and duration', () => {
  const meta = parseMetaText('2026-12-25 18:39:21 | 08:47');
  assert.equal(meta.recordedAtText, '2026-12-25 18:39:21');
  assert.equal(meta.durationText, '08:47');

  const empty = parseMetaText('');
  assert.equal(empty.recordedAtText, '');
  assert.equal(empty.durationText, '');
});

test('sanitizeSegment strips unsafe filename characters and enforces maxLen', () => {
  assert.equal(sanitizeSegment('Q4: Sync / Notes *2026*?'), 'Q4-_Sync_-_Notes_-2026');
  assert.equal(sanitizeSegment('   ', 50, 'fallback'), 'fallback');
  assert.equal(sanitizeSegment('a'.repeat(80), 20).length, 20);
});

test('buildFilename formats timestamp, title, short ID, and extension', () => {
  const name = buildFilename({
    recordedAtText: '2026-12-25 18:39:21',
    title: 'Design Review: API/CLI',
    recordingId: 'AbCdEf12GhIjKl34MnOp',
    format: 'ogg',
  });
  assert.equal(name, '2026-12-25_18-39-21_Design_Review-_API-CLI_AbCdEf12.ogg');
});

test('.gitignore blocks all sensitive personal data paths via git check-ignore', () => {
  const sensitivePaths = [
    '.env',
    '.env.local',
    '.state/browser-profile/Cookies',
    '.state/sync-manifest.json',
    '.state/google-tasks-credentials.json',
    '.state/google-tasks-token.json',
    '.state/google-tasks-exports.json',
    'client_secret_123456.apps.googleusercontent.com.json',
    'google-tasks-credentials.json',
    'google-tasks-token.json',
    '00_profiles/people.json',
    '00_profiles/people.json.12345.tmp',
    '00_profiles/dictionary.json',
    '00_profiles/dictionary.json.12345.tmp',
    '00_profiles/embeddings/user.json',
    '00_profiles/samples/user/clip.wav',
    '00_profiles/unidentified/rec/SPEAKER_00.wav',
    '01_inbox/meeting.ogg',
    '02_to_process/meeting.mp3',
    '03_processed/meeting.m4a',
    '04_transcripts/meeting.md',
    '04_transcripts/meeting.transcript.json',
    '05_outputs/meeting.summary.md',
    'scripts/__pycache__/speaker_profiles.cpython-310.pyc',
  ];

  const stdout = execFileSync('git', ['check-ignore', ...sensitivePaths], {
    cwd: PROJECT_ROOT,
    encoding: 'utf8',
  });
  const ignored = new Set(stdout.trim().split(/\r?\n/).filter(Boolean));

  for (const p of sensitivePaths) {
    assert.ok(ignored.has(p), `Expected sensitive path to be git-ignored: ${p}`);
  }
});

test('recommended ADRs exist in docs/adr/', () => {
  const adrDir = path.join(PROJECT_ROOT, 'docs', 'adr');
  const files = fs.readdirSync(adrDir).filter((f) => /^\d{4}-.*\.md$/.test(f)).sort();
  assert.ok(files.length >= 4, `Expected at least 4 ADRs, found ${files.length}`);
});

test('PowerShell scripts pass syntax validation and transcribe_agy.ps1 -DryRun exits 0', () => {
  const psScripts = [
    'scripts/run_sync.ps1',
    'scripts/transcribe_agy.ps1',
    'scripts/install_schedule.ps1',
    'scripts/open_dashboard.ps1',
  ];

  const parseCmd =
    `$files = @(${psScripts.map((f) => `'${f}'`).join(', ')}); ` +
    `foreach ($f in $files) { ` +
    `  $errs = $null; ` +
    `  [void][System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $f), [ref]$null, [ref]$errs); ` +
    `  if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_ }; exit 1 } ` +
    `}`;

  execFileSync('powershell.exe', ['-NoProfile', '-Command', parseCmd], {
    cwd: PROJECT_ROOT,
    stdio: 'pipe',
  });

  const dryRunOut = execFileSync(
    'powershell.exe',
    ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'scripts/transcribe_agy.ps1', '-DryRun'],
    { cwd: PROJECT_ROOT, encoding: 'utf8' }
  );
  assert.match(dryRunOut, /Dry run complete|No audio recordings found/i);
});

test('profiles_ui.mjs passes syntax check and exposes dashboard Process and Dictionary controls', () => {
  execFileSync(process.execPath, ['--check', 'scripts/profiles_ui.mjs'], {
    cwd: PROJECT_ROOT,
    stdio: 'pipe',
  });
  const src = fs.readFileSync(path.join(PROJECT_ROOT, 'scripts', 'profiles_ui.mjs'), 'utf8');
  assert.match(src, /id="btnProcessQueue"/);
  assert.match(src, /btn-process-rec/);
  assert.match(src, /pathname === '\/api\/transcribe'/);
  assert.match(src, /data-tab="dictionary"/);
  assert.match(src, /id="addDictForm"/);
  assert.match(src, /pathname === '\/api\/dictionary'/);
  assert.match(src, /id="actionItemsCard"/);
  assert.match(src, /id="btnExportGTasks"/);
  assert.match(src, /pathname === '\/api\/google-tasks\/export'/);
  assert.match(src, /pathname === '\/api\/recording\/action-items'/);
});

test('google_tasks.mjs selection parsing, due date formatting, and payload building', () => {
  execFileSync(process.execPath, ['--check', 'scripts/google_tasks.mjs'], {
    cwd: PROJECT_ROOT,
    stdio: 'pipe',
  });

  assert.deepEqual(parseSelectionInput('all', 4), [0, 1, 2, 3]);
  assert.deepEqual(parseSelectionInput('1, 3, 2-4', 5), [0, 1, 2, 3]);
  assert.deepEqual(parseSelectionInput('', 5), []);
  assert.throws(() => parseSelectionInput('6', 5), /out of range/i);
  assert.throws(() => parseSelectionInput('4-2', 5), /Invalid range/i);

  assert.equal(formatDueRfc3339('2026-12-31'), '2026-12-31T00:00:00.000Z');
  assert.equal(formatDueRfc3339(''), undefined);
  assert.throws(() => formatDueRfc3339('31-12-2026'), /Invalid due date/i);

  const payload = buildTaskPayload('Update project roadmap', {
    includeContext: true,
    recordingTitle: 'Weekly Planning',
    recordedAt: '2026-12-28 09:36:33',
    recordingStem: 'demo_stem',
    due: '2026-12-29',
  });
  assert.equal(payload.title, 'Update project roadmap');
  assert.equal(payload.due, '2026-12-29T00:00:00.000Z');
  assert.match(payload.notes, /Source: Weekly Planning/);
  assert.match(payload.notes, /Recording ID: demo_stem/);

  const noCtx = buildTaskPayload('Send weekly report', { includeContext: false });
  assert.equal(noCtx.notes, undefined);

  const cliOpts = parseTasksCliArgs(['export', '--recording', 'abc', '--items', '1,3', '--due', '2026-12-31', '--dry-run']);
  assert.equal(cliOpts.command, 'export');
  assert.equal(cliOpts.recording, 'abc');
  assert.equal(cliOpts.items, '1,3');
  assert.equal(cliOpts.due, '2026-12-31');
  assert.equal(cliOpts.dryRun, true);
});

test('google_tasks.mjs credential loading and mocked export with history tracking', async () => {
  const tmpDir = fs.mkdtempSync(path.join(PROJECT_ROOT, '.state', 'test_gtasks_'));
  try {
    const credFile = path.join(tmpDir, 'creds.json');
    fs.writeFileSync(
      credFile,
      JSON.stringify({ installed: { client_id: 'cid-file', client_secret: 'csec-file' } }),
      'utf8'
    );
    const fromFile = loadOAuthCredentials({}, credFile);
    assert.equal(fromFile.clientId, 'cid-file');
    assert.equal(fromFile.clientSecret, 'csec-file');

    const fromEnv = loadOAuthCredentials(
      { GOOGLE_TASKS_CLIENT_ID: 'cid-env', GOOGLE_TASKS_CLIENT_SECRET: 'csec-env' },
      path.join(tmpDir, 'missing.json')
    );
    assert.equal(fromEnv.clientId, 'cid-env');
    assert.equal(fromEnv.source, '.env');

    const exportsPath = path.join(tmpDir, 'exports.json');
    const calls = [];
    const mockFetch = async (url, init) => {
      calls.push({ url, method: init.method, body: JSON.parse(init.body) });
      return {
        ok: true,
        status: 200,
        json: async () => ({
          id: `task_${calls.length}`,
          title: JSON.parse(init.body).title,
          notes: JSON.parse(init.body).notes,
          due: JSON.parse(init.body).due,
          status: 'needsAction',
        }),
      };
    };

    const dry = await exportActionItems({
      stem: 'rec_1',
      items: ['Task A'],
      dryRun: true,
      exportsPath,
      accessToken: 'tok',
      fetchImpl: mockFetch,
    });
    assert.equal(dry.dryRun, true);
    assert.equal(calls.length, 0);
    assert.equal(getExportHistory('rec_1', exportsPath).length, 0);

    const live = await exportActionItems({
      stem: 'rec_1',
      items: [{ title: 'Update project roadmap', originalText: 'Update project roadmap' }, 'Send weekly report'],
      taskListId: 'list_123',
      taskListTitle: 'My Tasks',
      due: '2026-12-30',
      recordingTitle: 'Weekly Planning',
      recordedAt: '2026-12-28 09:36:33',
      exportsPath,
      accessToken: 'tok',
      fetchImpl: mockFetch,
    });
    assert.equal(live.exportedCount, 2);
    assert.equal(calls.length, 2);
    assert.match(calls[0].url, /\/lists\/list_123\/tasks$/);
    assert.equal(calls[0].body.title, 'Update project roadmap');
    assert.equal(calls[0].body.due, '2026-12-30T00:00:00.000Z');

    const history = getExportHistory('rec_1', exportsPath);
    assert.equal(history.length, 2);
    assert.equal(history[0].task_list_title, 'My Tasks');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
