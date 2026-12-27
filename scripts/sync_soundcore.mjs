import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import dotenv from 'dotenv';
import { chromium } from 'playwright';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

dotenv.config({ path: path.join(PROJECT_ROOT, '.env') });

const HUB_HOME_URL = 'https://ai.soundcore.com/home';
const STATE_DIR = path.join(PROJECT_ROOT, '.state');
const PROFILE_DIR = path.join(STATE_DIR, 'browser-profile');
const MANIFEST_PATH = path.join(STATE_DIR, 'sync-manifest.json');
const RECORDING_URL_RE = /\/file\/([^/?#]+)/;
const LOGIN_URL_RE = /\/login(?:[/?#]|$)/i;

function printHelp() {
  console.log(`Soundcore Work Cloud Sync (ai.soundcore.com -> local inbox)

Usage:
  node scripts/sync_soundcore.mjs [options]

Options:
  --login            Open a visible browser to sign in and save the session
  --sync             When combined with --login, also sync right after login
  --headed           Run Chromium with a visible window
  --headless         Run Chromium in headless mode
  --format <ogg|mp3> Audio format to export (default: SOUNDCORE_FORMAT or ogg)
  --inbox <dir>      Destination folder (default: SOUNDCORE_INBOX_DIR or 01_inbox)
  --limit <N>        Maximum number of new recordings to download in this run
  --dry-run          Discover recordings and list what would be downloaded
  --full             Scan all recordings (ignore SOUNDCORE_STOP_AFTER_KNOWN)
  --force            Re-download recordings even if already recorded in manifest
  -h, --help         Show this help message

Examples:
  npm run login
  npm run sync:dry-run
  npm run sync
  node scripts/sync_soundcore.mjs --format mp3 --limit 5
`);
}

function parseBoolEnv(val, defaultValue) {
  if (val === undefined || val === '') return defaultValue;
  const normalized = String(val).trim().toLowerCase();
  if (['1', 'true', 'yes', 'on'].includes(normalized)) return true;
  if (['0', 'false', 'no', 'off'].includes(normalized)) return false;
  return defaultValue;
}

function parseArgs(argv) {
  const opts = {
    help: false,
    login: false,
    syncAfterLogin: false,
    headless: parseBoolEnv(process.env.SOUNDCORE_HEADLESS, true),
    format: (process.env.SOUNDCORE_FORMAT || 'ogg').trim().toLowerCase(),
    inbox: (process.env.SOUNDCORE_INBOX_DIR || '01_inbox').trim(),
    limit: 0,
    dryRun: false,
    full: false,
    force: false,
    stopAfterKnown: Number.parseInt(process.env.SOUNDCORE_STOP_AFTER_KNOWN ?? '20', 10),
  };

  if (Number.isNaN(opts.stopAfterKnown) || opts.stopAfterKnown < 0) {
    opts.stopAfterKnown = 20;
  }

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') {
      opts.help = true;
    } else if (arg === '--login') {
      opts.login = true;
    } else if (arg === '--sync') {
      opts.syncAfterLogin = true;
    } else if (arg === '--headed') {
      opts.headless = false;
    } else if (arg === '--headless') {
      opts.headless = true;
    } else if (arg === '--dry-run') {
      opts.dryRun = true;
    } else if (arg === '--full') {
      opts.full = true;
    } else if (arg === '--force') {
      opts.force = true;
    } else if (arg === '--format' || arg.startsWith('--format=')) {
      const value = arg.includes('=') ? arg.split('=')[1] : argv[++i];
      if (!value) throw new Error('Missing value for --format (expected ogg or mp3).');
      opts.format = value.trim().toLowerCase();
    } else if (arg === '--inbox' || arg.startsWith('--inbox=')) {
      const value = arg.includes('=') ? arg.slice('--inbox='.length) : argv[++i];
      if (!value) throw new Error('Missing value for --inbox.');
      opts.inbox = value.trim();
    } else if (arg === '--limit' || arg.startsWith('--limit=')) {
      const raw = arg.includes('=') ? arg.split('=')[1] : argv[++i];
      const n = Number.parseInt(raw, 10);
      if (Number.isNaN(n) || n < 0) {
        throw new Error(`Invalid --limit value: ${raw}`);
      }
      opts.limit = n;
    } else {
      throw new Error(`Unknown argument: ${arg}. Run with --help for usage.`);
    }
  }

  if (!['ogg', 'mp3'].includes(opts.format)) {
    throw new Error(`Invalid format "${opts.format}". Expected "ogg" or "mp3".`);
  }

  if (opts.login) {
    opts.headless = false;
  }

  opts.inboxPath = path.isAbsolute(opts.inbox)
    ? opts.inbox
    : path.resolve(PROJECT_ROOT, opts.inbox);

  return opts;
}

function loadManifest() {
  if (!fs.existsSync(MANIFEST_PATH)) {
    return { version: 1, lastSyncAt: null, recordings: {} };
  }
  const raw = fs.readFileSync(MANIFEST_PATH, 'utf8');
  const data = JSON.parse(raw);
  if (!data || typeof data !== 'object' || typeof data.recordings !== 'object') {
    throw new Error(`Corrupt manifest at ${MANIFEST_PATH}.`);
  }
  return {
    version: data.version || 1,
    lastSyncAt: data.lastSyncAt || null,
    recordings: data.recordings,
  };
}

function saveManifestAtomic(manifest) {
  fs.mkdirSync(STATE_DIR, { recursive: true });
  const tmpPath = `${MANIFEST_PATH}.${process.pid}.tmp`;
  fs.writeFileSync(tmpPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');
  fs.renameSync(tmpPath, MANIFEST_PATH);
}

function parseMetaText(metaText) {
  const cleaned = (metaText || '').replace(/\s+/g, ' ').trim();
  const [recordedPart = '', durationPart = ''] = cleaned.split('|').map((s) => s.trim());
  return {
    recordedAtText: recordedPart,
    durationText: durationPart,
  };
}

function sanitizeSegment(text, maxLen = 50, fallback = 'recording') {
  const cleaned = (text || '')
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, '-')
    .replace(/\s+/g, '_')
    .replace(/-+/g, '-')
    .replace(/_+/g, '_')
    .replace(/^[._-]+|[._-]+$/g, '')
    .slice(0, maxLen)
    .replace(/[._-]+$/g, '');
  return cleaned || fallback;
}

function buildFilename({ recordedAtText, title, recordingId, format }) {
  const tsMatch = (recordedAtText || '').match(/(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2}):(\d{2})/);
  const stamp = tsMatch ? `${tsMatch[1]}_${tsMatch[2]}-${tsMatch[3]}-${tsMatch[4]}` : 'unknown-date';
  const safeTitle = sanitizeSegment(title, 50, 'recording');
  const shortId = recordingId.replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 8) || 'id';
  return `${stamp}_${safeTitle}_${shortId}.${format}`;
}

async function isDashboardVisible(page) {
  const panelVisible = await page.locator('.filelist-panel, .file-cards').first().isVisible().catch(() => false);
  if (panelVisible) return true;
  const topBarVisible = await page.locator('.top-nav-bar').first().isVisible().catch(() => false);
  return topBarVisible && !LOGIN_URL_RE.test(page.url());
}

async function waitForAuthOrLogin(page, timeoutMs = 20_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const url = page.url();
    if (LOGIN_URL_RE.test(url)) {
      return 'login';
    }
    if (await isDashboardVisible(page)) {
      return 'authenticated';
    }
    await page.waitForTimeout(400);
  }
  return LOGIN_URL_RE.test(page.url()) ? 'login' : 'unknown';
}

async function checkTermsCheckboxIfNeeded(page, loginButton) {
  if (!(await loginButton.isDisabled().catch(() => false))) {
    return;
  }

  const nativeCheckbox = page.locator('input[type="checkbox"]').first();
  if ((await nativeCheckbox.count()) > 0) {
    await nativeCheckbox.check({ force: true }).catch(() => nativeCheckbox.click({ force: true }));
    await page.waitForTimeout(300);
    if (!(await loginButton.isDisabled().catch(() => false))) return;
  }

  const roleCheckbox = page.getByRole('checkbox').first();
  if (await roleCheckbox.isVisible().catch(() => false)) {
    await roleCheckbox.click();
    await page.waitForTimeout(300);
    if (!(await loginButton.isDisabled().catch(() => false))) return;
  }

  const namedCheckbox = page.getByLabel(/checkbox/i).first();
  if (await namedCheckbox.isVisible().catch(() => false)) {
    await namedCheckbox.click();
    await page.waitForTimeout(300);
    if (!(await loginButton.isDisabled().catch(() => false))) return;
  }

  const agreementRow = page.getByText(/By continuing, you agree/i).first();
  if (await agreementRow.isVisible().catch(() => false)) {
    const parentCheckbox = agreementRow
      .locator('xpath=ancestor-or-self::*[position()<=3]')
      .locator('.ant-checkbox, .ant-checkbox-input, [class*="checkbox"]')
      .first();
    if ((await parentCheckbox.count()) > 0 && (await parentCheckbox.isVisible().catch(() => false))) {
      await parentCheckbox.click();
    } else {
      await agreementRow.click({ position: { x: 8, y: 10 } });
    }
    await page.waitForTimeout(400);
  }
}

async function attemptEnvLogin(page) {
  const email = (process.env.SOUNDCORE_EMAIL || '').trim();
  const password = process.env.SOUNDCORE_PASSWORD || '';
  if (!email || !password) {
    return false;
  }

  console.log('Session expired or missing. Attempting login with credentials from .env...');

  const emailInput = page
    .getByPlaceholder('Email')
    .or(page.getByRole('textbox', { name: 'Email' }))
    .first();
  const passwordInput = page
    .getByPlaceholder('Password')
    .or(page.getByRole('textbox', { name: 'Password' }))
    .first();
  const loginButton = page.getByRole('button', { name: 'Log In' }).first();

  await emailInput.waitFor({ state: 'visible', timeout: 15_000 });
  await emailInput.fill(email);
  await passwordInput.fill(password);
  await page.waitForTimeout(300);

  await checkTermsCheckboxIfNeeded(page, loginButton);

  const enabledDeadline = Date.now() + 3_000;
  while (Date.now() < enabledDeadline && (await loginButton.isDisabled().catch(() => true))) {
    await page.waitForTimeout(200);
  }

  if (await loginButton.isDisabled().catch(() => true)) {
    throw new Error(
      'Log In button remained disabled after filling credentials (terms checkbox selector may have changed). Run "npm run login" to sign in interactively.'
    );
  }

  await loginButton.click();

  const state = await waitForAuthOrLoginAfterSubmit(page, 30_000);
  if (state !== 'authenticated') {
    throw new Error(
      'Automated login did not reach the Soundcore dashboard (check .env credentials, MFA, or CAPTCHA). Run "npm run login" to sign in interactively.'
    );
  }

  await page.waitForTimeout(1500);
  return true;
}

async function waitForAuthOrLoginAfterSubmit(page, timeoutMs = 30_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!LOGIN_URL_RE.test(page.url()) && (await isDashboardVisible(page))) {
      return 'authenticated';
    }
    await page.waitForTimeout(500);
  }
  return 'login';
}

async function ensureAuthenticated(page, opts) {
  console.log(`Opening ${HUB_HOME_URL} ...`);
  await page.goto(HUB_HOME_URL, { waitUntil: 'domcontentloaded', timeout: 45_000 });

  let state = await waitForAuthOrLogin(page, 20_000);

  if (state === 'authenticated') {
    console.log('Authenticated session active.');
    return;
  }

  if (opts.login) {
    console.log('\nPlease sign in to your Soundcore account in the open browser window.');
    console.log('Waiting up to 5 minutes for login to complete...');
    const deadline = Date.now() + 300_000;
    while (Date.now() < deadline) {
      const currentUrl = page.url();
      const onHubOrigin = /^https:\/\/ai\.soundcore\.com\//i.test(currentUrl);
      if (onHubOrigin && !LOGIN_URL_RE.test(currentUrl) && (await isDashboardVisible(page))) {
        await page.waitForTimeout(2000);
        console.log('Login detected and browser session saved to .state/browser-profile.');
        return;
      }
      await page.waitForTimeout(1000);
    }
    throw new Error('Timed out waiting for login completion (5 minutes).');
  }

  const loggedInWithEnv = await attemptEnvLogin(page);
  if (!loggedInWithEnv) {
    throw new Error(
      'Not signed in (session missing or expired). Run "npm run login" to sign in interactively, or configure SOUNDCORE_EMAIL and SOUNDCORE_PASSWORD in .env.'
    );
  }
}

async function loadAllRecordingCards(page) {
  const container = page.locator('.file-cards').first();
  const hasContainer = await container.waitFor({ state: 'visible', timeout: 15_000 }).then(() => true).catch(() => false);
  if (!hasContainer) {
    return 0;
  }

  let stablePasses = 0;
  let lastCount = await page.locator('.file-card').count();

  for (let pass = 0; pass < 100 && stablePasses < 2; pass++) {
    await container.evaluate((el) => {
      el.scrollTop = el.scrollHeight;
    });
    await page.waitForTimeout(800);
    const currentCount = await page.locator('.file-card').count();
    if (currentCount > lastCount) {
      lastCount = currentCount;
      stablePasses = 0;
    } else {
      stablePasses++;
    }
  }

  await container.evaluate((el) => {
    el.scrollTop = 0;
  });
  await page.waitForTimeout(300);

  return lastCount;
}

async function selectCardAndGetId(page, index) {
  const card = page.locator('.file-card').nth(index);
  await card.scrollIntoViewIfNeeded();

  const title = (await card.locator('h3.file-title').first().textContent().catch(() => ''))?.trim() || 'recording';
  const metaText = (await card.locator('span.file-datetime-text').first().textContent().catch(() => ''))?.trim() || '';

  await card.click();

  await page.waitForFunction(
    (idx) => {
      const cards = document.querySelectorAll('.file-card');
      const selected = cards[idx]?.classList.contains('selected');
      return Boolean(selected && /\/file\/([^/?#]+)/.test(window.location.href));
    },
    index,
    { timeout: 15_000 }
  );

  const match = page.url().match(RECORDING_URL_RE);
  if (!match) {
    throw new Error(`Could not extract recording ID from URL: ${page.url()}`);
  }

  // Allow React state and top-right action bar controls to finish rendering for the selected item
  await page.waitForTimeout(250);

  return {
    recordingId: match[1],
    title,
    metaText,
    ...parseMetaText(metaText),
  };
}

async function exportCurrentRecording(page, { format, destPath }) {
  const ellipsisBtn = page
    .getByRole('button')
    .filter({ has: page.getByRole('img', { name: 'ellipsis' }) })
    .or(page.locator('.nav-actions button.ant-dropdown-trigger'))
    .first();

  await ellipsisBtn.waitFor({ state: 'visible', timeout: 15_000 });
  await ellipsisBtn.click();

  const exportMenuItem = page
    .getByRole('menuitem', { name: 'Export Audio' })
    .or(page.locator('li.ant-dropdown-menu-item[data-menu-id$="-export-audio"]'))
    .first();

  await exportMenuItem.waitFor({ state: 'visible', timeout: 10_000 });
  await exportMenuItem.click();

  const dialog = page.getByRole('dialog').filter({ hasText: 'Export Audio' }).first();
  await dialog.waitFor({ state: 'visible', timeout: 10_000 });

  const formatLabel = format.toUpperCase();
  const formatOption = dialog.locator('.format-option-item').filter({ hasText: formatLabel }).first();
  await formatOption.waitFor({ state: 'visible', timeout: 5_000 });
  await formatOption.click();

  const exportBtn = dialog
    .locator('button.export-btn')
    .or(dialog.getByRole('button', { name: 'Export' }))
    .first();

  const downloadPromise = page.waitForEvent('download', { timeout: 120_000 });
  await exportBtn.click();
  const download = await downloadPromise;

  const tempPartPath = path.join(path.dirname(destPath), `.${path.basename(destPath)}.part`);
  try {
    await download.saveAs(tempPartPath);
    const stats = fs.statSync(tempPartPath);
    if (!stats.size || stats.size <= 0) {
      throw new Error('Downloaded file was empty (0 bytes).');
    }
    fs.renameSync(tempPartPath, destPath);
    return stats.size;
  } catch (err) {
    if (fs.existsSync(tempPartPath)) {
      fs.unlinkSync(tempPartPath);
    }
    throw err;
  } finally {
    const stillVisible = await dialog.isVisible().catch(() => false);
    if (stillVisible) {
      const closed = await dialog.waitFor({ state: 'hidden', timeout: 5_000 }).then(() => true).catch(() => false);
      if (!closed) {
        const closeBtn = dialog.getByRole('button', { name: 'Close' }).first();
        if (await closeBtn.isVisible().catch(() => false)) {
          await closeBtn.click().catch(() => {});
        } else {
          await page.keyboard.press('Escape').catch(() => {});
        }
      }
    }
  }
}

async function dismissOpenOverlays(page) {
  const dialog = page.getByRole('dialog').filter({ hasText: 'Export Audio' }).first();
  if (await dialog.isVisible().catch(() => false)) {
    const closeBtn = dialog.getByRole('button', { name: 'Close' }).first();
    if (await closeBtn.isVisible().catch(() => false)) {
      await closeBtn.click().catch(() => {});
      await page.waitForTimeout(200);
    }
  }
  await page.keyboard.press('Escape').catch(() => {});
  await page.waitForTimeout(200);
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    process.exit(0);
  }

  fs.mkdirSync(STATE_DIR, { recursive: true });
  fs.mkdirSync(PROFILE_DIR, { recursive: true });
  fs.mkdirSync(opts.inboxPath, { recursive: true });

  const manifest = loadManifest();
  let context;
  let exitCode = 0;

  try {
    context = await chromium.launchPersistentContext(PROFILE_DIR, {
      headless: opts.headless,
      acceptDownloads: true,
      viewport: { width: 1440, height: 900 },
    });

    const page = context.pages()[0] || (await context.newPage());
    await ensureAuthenticated(page, opts);

    if (opts.login && !opts.syncAfterLogin) {
      return;
    }

    const totalCards = await loadAllRecordingCards(page);
    console.log(`Found ${totalCards} recording(s) in Soundcore Online Hub.`);

    if (totalCards === 0) {
      return;
    }

    let downloaded = 0;
    let wouldDownload = 0;
    let skipped = 0;
    let failed = 0;
    let consecutiveKnown = 0;

    for (let i = 0; i < totalCards; i++) {
      let info;
      try {
        info = await selectCardAndGetId(page, i);
      } catch (err) {
        failed++;
        console.error(`[${i + 1}/${totalCards}] Failed to select recording: ${err.message}`);
        await dismissOpenOverlays(page);
        continue;
      }

      const alreadySynced = Boolean(manifest.recordings[info.recordingId]);
      if (alreadySynced && !opts.force) {
        skipped++;
        consecutiveKnown++;
        console.log(`[${i + 1}/${totalCards}] Skip (already synced): ${info.recordingId} (${info.recordedAtText || info.title})`);
        if (!opts.full && opts.stopAfterKnown > 0 && consecutiveKnown >= opts.stopAfterKnown) {
          console.log(`Reached ${consecutiveKnown} consecutive already-synced recordings; stopping scan early (use --full to scan all).`);
          break;
        }
        continue;
      }

      consecutiveKnown = 0;
      const filename = buildFilename({
        recordedAtText: info.recordedAtText,
        title: info.title,
        recordingId: info.recordingId,
        format: opts.format,
      });
      const destPath = path.join(opts.inboxPath, filename);

      if (opts.dryRun) {
        wouldDownload++;
        console.log(`[${i + 1}/${totalCards}] [dry-run] Would download -> ${filename} (${info.metaText || info.recordingId})`);
        if (opts.limit > 0 && wouldDownload >= opts.limit) {
          console.log(`Reached --limit ${opts.limit}.`);
          break;
        }
        continue;
      }

      try {
        console.log(`[${i + 1}/${totalCards}] Downloading -> ${filename} ...`);
        const sizeBytes = await exportCurrentRecording(page, { format: opts.format, destPath });
        const now = new Date().toISOString();
        manifest.recordings[info.recordingId] = {
          id: info.recordingId,
          title: info.title,
          recordedAtText: info.recordedAtText,
          durationText: info.durationText,
          format: opts.format,
          filename,
          downloadedAt: now,
          sizeBytes,
        };
        manifest.lastSyncAt = now;
        saveManifestAtomic(manifest);
        downloaded++;
        console.log(`[${i + 1}/${totalCards}] Saved ${filename} (${(sizeBytes / 1024).toFixed(1)} KB).`);

        if (opts.limit > 0 && downloaded >= opts.limit) {
          console.log(`Reached --limit ${opts.limit}.`);
          break;
        }

        await page.waitForTimeout(500);
      } catch (err) {
        failed++;
        console.error(`[${i + 1}/${totalCards}] Failed to export ${info.recordingId}: ${err.message}`);
        await dismissOpenOverlays(page);
      }
    }

    if (opts.dryRun) {
      console.log(`\nSummary (dry-run): found=${totalCards}, would_download=${wouldDownload}, skipped=${skipped}, failed=${failed}`);
    } else {
      console.log(`\nSummary: found=${totalCards}, downloaded=${downloaded}, skipped=${skipped}, failed=${failed}`);
    }

    if (failed > 0) {
      exitCode = 1;
    }
  } finally {
    if (context) {
      await context.close().catch(() => {});
    }
  }

  if (exitCode !== 0) {
    process.exit(exitCode);
  }
}

export {
  parseBoolEnv,
  parseArgs,
  parseMetaText,
  sanitizeSegment,
  buildFilename,
};

const isDirectRun =
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isDirectRun) {
  main().catch((err) => {
    console.error(`Error: ${err.message}`);
    process.exit(1);
  });
}
