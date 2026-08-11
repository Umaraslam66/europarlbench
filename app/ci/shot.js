/* Screenshot + console-error check for one page state. Serves nothing itself —
 * point it at a running server (python3 -m http.server -d app/site 8123).
 *
 *   node shot.js <url> <out.png> [--eval "JS"] [--wait ms] [--mobile] [--full]
 *
 * Exits non-zero if the page raised a console error or failed to load. The
 * optional --eval runs after load — "EPB.applyTo(9999, true)" jumps the player
 * to the roll call, which is the state worth shooting. EPB_BROWSER overrides
 * the browser binary, same convention as smoke.js.
 *
 *   node shot.js http://127.0.0.1:8123/ landing.png
 *   node shot.js "http://127.0.0.1:8123/#fdi-screening--e0" rollcall.png \
 *     --eval "EPB.applyTo(9999, true)"
 */
'use strict';
const puppeteer = require('puppeteer');

async function main() {
  const [url, out] = process.argv.slice(2);
  if (!url || !out) {
    console.error('usage: node shot.js <url> <out.png> [--eval JS] [--wait ms] [--mobile] [--full]');
    process.exit(2);
  }
  const argv = process.argv.slice(4);
  const get = f => { const i = argv.indexOf(f); return i >= 0 ? argv[i + 1] : null; };
  const evalJs = get('--eval');
  const waitMs = +(get('--wait') || 900);
  const mobile = argv.includes('--mobile');
  const full = argv.includes('--full');

  const launchOptions = { headless: 'new', args: ['--force-device-scale-factor=2'] };
  if (process.env.EPB_BROWSER) launchOptions.executablePath = process.env.EPB_BROWSER;
  const browser = await puppeteer.launch(launchOptions);
  try {
    await run(browser, url, out, { evalJs, waitMs, mobile, full });
  } finally {
    await browser.close();
  }
}

async function run(browser, url, out, { evalJs, waitMs, mobile, full }) {
  const page = await browser.newPage();
  await page.setViewport(mobile ? { width: 390, height: 844, deviceScaleFactor: 2 }
                                : { width: 1440, height: 940, deviceScaleFactor: 2 });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push(String(e)));
  page.on('requestfailed', r => {
    if (!r.failure().errorText.includes('ERR_ABORTED')) {
      errors.push(`request failed: ${r.url()} ${r.failure().errorText}`);
    }
  });

  await page.goto(url, { waitUntil: 'networkidle0', timeout: 30000 });
  if (evalJs) await page.evaluate(evalJs);
  await new Promise(r => setTimeout(r, waitMs));
  await page.screenshot({ path: out, fullPage: full });

  if (errors.length) {
    console.error(`CONSOLE ERRORS (${errors.length}):`);
    for (const e of errors) console.error('  ' + e);
    process.exitCode = 1;
    return;
  }
  console.log(`ok ${out}`);
}

main().catch(e => { console.error(e); process.exit(1); });
