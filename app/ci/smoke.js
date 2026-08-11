/**
 * Load the episode player in a headless browser against the synthetic fixture
 * and fail on any console error, page error, failed request, or missing
 * chamber.
 *
 * Usage:
 *   node app/ci/smoke.js http://127.0.0.1:8123
 *
 * Locally you can point it at a Chromium you already have instead of letting
 * puppeteer download one:
 *   EPB_BROWSER=/path/to/your/chromium \
 *     node app/ci/smoke.js http://127.0.0.1:8123
 */

const puppeteer = require('puppeteer');

const URL = process.argv[2] || 'http://127.0.0.1:8123';
const TIMEOUT = 30000;

// Noise that says nothing about whether the app works. Nothing is on this list
// today: the site ships a favicon and fetches only files the export writes, so
// every 404 is a real fault.
const IGNORE = [];

function ignored(text) {
  return IGNORE.some((re) => re.test(text));
}

(async () => {
  const launchOptions = {
    headless: 'new',
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'],
  };
  if (process.env.EPB_BROWSER) launchOptions.executablePath = process.env.EPB_BROWSER;

  const browser = await puppeteer.launch(launchOptions);
  const problems = [];

  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1400, height: 950 });

    page.on('console', (msg) => {
      if (msg.type() !== 'error') return;
      const text = msg.text();
      const where = (msg.location() && msg.location().url) || '';
      if (!ignored(text) && !ignored(where)) {
        problems.push(`console error: ${text}${where ? ` (${where})` : ''}`);
      }
    });
    page.on('pageerror', (err) => {
      problems.push(`page error: ${err && err.message ? err.message : err}`);
    });
    page.on('requestfailed', (req) => {
      const url = req.url();
      if (!ignored(url)) problems.push(`request failed: ${url}`);
    });
    page.on('response', (res) => {
      if (res.status() >= 400 && !ignored(res.url())) {
        problems.push(`HTTP ${res.status()}: ${res.url()}`);
      }
    });

    console.log(`opening ${URL}`);
    await page.goto(URL, { waitUntil: 'networkidle2', timeout: TIMEOUT });

    // The rail comes from data/episodes/index.json, the transcript and the
    // chamber from the first episode payload. The chamber is drawn into a
    // <canvas>, so "did it render" means the canvas has real pixel dimensions.
    await page.waitForFunction(
      () => document.querySelectorAll('#episodeList .ep-chip').length > 0
         && document.querySelectorAll('#epScript [data-step]').length > 0
         && (() => { const c = document.querySelector('#hemiCanvas canvas');
                     return c && c.width > 10 && c.height > 10; })(),
      { timeout: TIMEOUT },
    );

    const size = await page.$eval('#hemiCanvas canvas', (c) => `${c.width}x${c.height}`);
    const episodes = await page.$$eval('#episodeList .ep-chip', (n) => n.length);
    const steps = await page.evaluate(() => window.EPB.steps());
    console.log(`rail shows ${episodes} episode(s); chamber canvas is ${size}; ${steps} steps`);

    // Step through the negotiation, then jump to the roll call — the sweep is
    // the riskiest drawing path.
    await page.evaluate(() => window.EPB.applyTo(Math.floor(window.EPB.steps() / 2), true));
    await new Promise((r) => setTimeout(r, 300));
    await page.evaluate(() => window.EPB.applyTo(9999, true));
    await new Promise((r) => setTimeout(r, 600));

    const verdictShown = await page.$eval('#epVerdict', (v) => !v.hidden);
    if (!verdictShown) problems.push('verdict never appeared at the roll call');
    const verdict = await page.$eval('#epVerdict', (v) => v.textContent.trim());
    if (!/PASSED|FELL SHORT/.test(verdict)) {
      problems.push(`verdict text looks wrong: ${JSON.stringify(verdict.slice(0, 60))}`);
    }
    const objectivesShown = await page.$eval('#epObjectives', (v) => !v.hidden);
    if (!objectivesShown) problems.push('objectives panel never appeared at the roll call');
    console.log(`  roll call rendered: ${verdict.split('\n')[0]}`);

    // The round ticks scrub back into the negotiation.
    const tick = await page.$('.ep-round-tick');
    if (tick) { await tick.click(); await new Promise((r) => setTimeout(r, 400)); }

    // Playback and the speed control.
    const play = await page.$('#epPlay');
    if (play) {
      await play.click();
      await new Promise((r) => setTimeout(r, 700));
      await page.evaluate(() => window.EPB.stop());
    }

    // Switching episodes fetches a second payload (one-episode fixtures skip).
    const chips = await page.$$('#episodeList .ep-chip');
    if (chips.length > 1) {
      await chips[1].click();
      await new Promise((r) => setTimeout(r, 900));
      console.log('  switched episode');
    }

    await new Promise((r) => setTimeout(r, 400));
  } catch (err) {
    problems.push(`smoke test threw: ${err && err.message ? err.message : err}`);
  } finally {
    await browser.close();
  }

  if (problems.length) {
    console.error(`\n${problems.length} problem(s):`);
    for (const p of [...new Set(problems)]) console.error(`  - ${p}`);
    process.exit(1);
  }
  console.log('\nno console errors, no failed requests. the player loads and votes.');
})();
