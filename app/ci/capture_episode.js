/**
 * Record an episode of the rapporteur game as a short shareable clip.
 *
 * The pacing is cinematic, not real-time: a beat on the title, the rounds
 * ticking past as the chamber's claimed stances shift, then the vote — whips,
 * the pre-noise read, and the realised roll call held long enough to read.
 * About 28 seconds at the default settings.
 *
 *   cd app/ci && npm install       # once; pulls puppeteer
 *   node capture_episode.js                          # fdi-screening--e0
 *   node capture_episode.js --episode ai-act-omnibus--e0
 *   node capture_episode.js --mobile --gif
 *
 * Needs ffmpeg on PATH. Output lands in app/capture/ (gitignored), .webm plus
 * a social-ready .mp4 (and .gif with --gif). Serves app/site itself, so run
 * `python3 app/export_episodes.py` first.
 */
'use strict';

const fs = require('fs');
const http = require('http');
const path = require('path');
const { spawnSync } = require('child_process');
const puppeteer = require('puppeteer');

const SITE = path.resolve(__dirname, '..', 'site');
const OUT = path.resolve(__dirname, '..', 'capture');

const TITLE_HOLD_MS = 2400;   // the still chamber + title
const ROUND_MS = 1150;        // per negotiation round
const ANNOUNCED_MS = 3400;    // the whips
const PRENOISE_MS = 3200;     // the deterministic read
const FINAL_MS = 5800;        // sweep + verdict, held

const VIEWS = {
  desktop: { width: 1440, height: 900, deviceScaleFactor: 2 },
  mobile: { width: 390, height: 844, deviceScaleFactor: 3, isMobile: true, hasTouch: true },
};

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8',
  '.woff2': 'font/woff2', '.png': 'image/png', '.svg': 'image/svg+xml',
};

function serve(dir) {
  return new Promise(resolve => {
    const server = http.createServer((req, res) => {
      const rel = decodeURIComponent(req.url.split('?')[0].split('#')[0]).replace(/^\/+/, '') || 'index.html';
      const file = path.join(dir, rel);
      if (!file.startsWith(dir)) { res.writeHead(403).end(); return; }
      fs.readFile(file, (err, buf) => {
        if (err) { res.writeHead(404).end('not found'); return; }
        res.writeHead(200, { 'content-type': MIME[path.extname(file)] || 'application/octet-stream' });
        res.end(buf);
      });
    });
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

function arg(name, fallback) {
  const i = process.argv.indexOf('--' + name);
  return i > -1 ? (process.argv[i + 1] || true) : fallback;
}
const flag = name => process.argv.includes('--' + name);

async function record(port, view, episodeId, wantGif) {
  const dims = VIEWS[view];
  const stem = `epb-episode-${episodeId}-${view}`;
  const webm = path.join(OUT, stem + '.webm');
  const mp4 = path.join(OUT, stem + '.mp4');
  fs.mkdirSync(OUT, { recursive: true });

  const browser = await puppeteer.launch({
    headless: true,
    args: ['--no-sandbox', '--hide-scrollbars', '--force-device-scale-factor=1',
           '--force-prefers-reduced-motion=no-preference'],
    defaultViewport: dims,
  });

  try {
    const page = await browser.newPage();
    await page.setViewport(dims);
    await page.emulateMediaFeatures([
      { name: 'prefers-reduced-motion', value: 'no-preference' },
    ]);
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));

    await page.goto(`http://127.0.0.1:${port}/index.html#${episodeId}`,
                    { waitUntil: 'networkidle0' });
    await page.waitForFunction(
      () => window.EPB && EPB.state.ep && EPB.steps() > 0
         && document.querySelector('#hemiCanvas canvas'),
      { timeout: 20000 });
    await page.evaluate(() => document.fonts.ready);
    await new Promise(r => setTimeout(r, 500));

    const meta = await page.evaluate(() => ({
      title: EPB.state.ep.title, rounds: EPB.state.ep.vote_round,
      steps: EPB.steps(),
    }));
    process.stderr.write(`  ${view}  ${meta.title} — ${meta.rounds} rounds\n`);

    const recorder = await page.screencast({ path: webm, fps: 30, scale: 2 });

    await new Promise(r => setTimeout(r, TITLE_HOLD_MS));
    // Walk the rounds: the chamber ticks, the script scrolls underneath.
    for (let r0 = 1; r0 <= meta.rounds; r0++) {
      await page.evaluate(r1 => EPB.jumpToRound(r1), r0);
      await page.evaluate(() => {
        const cur = document.querySelector('#epScript [data-now="1"]');
        if (cur) cur.scrollIntoView({ block: 'center', behavior: 'smooth' });
      });
      await new Promise(r => setTimeout(r, ROUND_MS));
    }
    // The vote, one phase at a time: last three steps are announced /
    // prenoise / final by construction.
    const jump = (back, ms) => page.evaluate(
      ([b]) => EPB.applyTo(EPB.steps() - 1 - b, 'scroll'), [back])
      .then(() => new Promise(r => setTimeout(r, ms)));
    await jump(2, ANNOUNCED_MS);
    await jump(1, PRENOISE_MS);
    await jump(0, FINAL_MS);

    await recorder.stop();
    if (errors.length) {
      process.stderr.write(`  ! page errors during capture:\n    ${errors.join('\n    ')}\n`);
    }

    const ff = spawnSync('ffmpeg', [
      '-y', '-loglevel', 'error', '-i', webm,
      '-c:v', 'libx264', '-preset', 'slow', '-crf', '20',
      '-pix_fmt', 'yuv420p',
      '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
      '-movflags', '+faststart', mp4,
    ], { stdio: 'inherit' });
    if (ff.status !== 0) process.stderr.write('  ! ffmpeg failed; the .webm is still there\n');

    if (wantGif) {
      const gif = path.join(OUT, stem + '.gif');
      const pal = path.join(OUT, `.${stem}.png`);
      const w = view === 'mobile' ? 420 : 900;
      spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', mp4,
        '-vf', `fps=18,scale=${w}:-1:flags=lanczos,palettegen=stats_mode=diff`, pal], { stdio: 'inherit' });
      spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', mp4, '-i', pal,
        '-lavfi', `fps=18,scale=${w}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4`,
        gif], { stdio: 'inherit' });
      fs.rmSync(pal, { force: true });
    }
    process.stderr.write(`  wrote ${mp4}\n`);
  } finally {
    await browser.close();
  }
}

(async () => {
  const episodeId = arg('episode', 'fdi-screening--e0');
  const views = flag('both') ? ['desktop', 'mobile']
              : flag('mobile') ? ['mobile'] : ['desktop'];
  const { server, port } = await serve(SITE);
  try {
    for (const v of views) await record(port, v, episodeId, flag('gif'));
  } finally {
    server.close();
  }
  const secs = (TITLE_HOLD_MS + 12 * ROUND_MS + ANNOUNCED_MS + PRENOISE_MS + FINAL_MS) / 1000;
  process.stderr.write(`\nclip length at 12 rounds: ~${secs.toFixed(1)}s\n`);
})();
