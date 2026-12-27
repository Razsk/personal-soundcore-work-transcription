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
    recordingId: 'SxCGbrFDkr3NgErjim5K',
    format: 'ogg',
  });
  assert.equal(name, '2026-12-25_18-39-21_Design_Review-_API-CLI_SxCGbrFD.ogg');
});

test('.gitignore blocks all sensitive personal data paths via git check-ignore', () => {
  const sensitivePaths = [
    '.env',
    '.env.local',
    '.state/browser-profile/Cookies',
    '.state/sync-manifest.json',
    '00_profiles/people.json',
    '00_profiles/people.json.12345.tmp',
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
