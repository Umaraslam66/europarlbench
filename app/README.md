# The site

One page: the rapporteur game, played back.

A model chairs a real EU bill. Eight party-group agents, grounded in real
manifestos and voting records, argue with it in public and in private channels.
When the chair calls the vote, a simulated 719-seat chamber decides. Every
message on screen comes from a committed episode record in `results/v21/` —
nothing is generated in the browser, nothing is fetched from anywhere.

Static: HTML, one stylesheet pair, one vanilla JS file, no build step, no
dependencies. It works from any file server.

```
app/site/index.html   the player (the whole site)
app/site/js/          the player
app/site/css/         app.css = tokens, masthead, rail, strip · episode.css = the player
app/site/data/        generated payloads (gitignored)
app/site/e/<id>.html  share stubs, one per episode (gitignored)
app/site/og/          social cards (gitignored)
```

## Build it and look at it

```
make site                                  # or: python3 app/export_episodes.py
python3 -m http.server -d app/site 8000
```

Then open http://127.0.0.1:8000. Each episode has its own URL:
`#fdi-screening--e0`.

Social cards are optional locally and need Pillow:

```
pip install -r app/requirements.txt
python3 app/render_episode_cards.py --force-placeholder
```

`--force-placeholder` is a preview only. Those cards point at an origin that
does not exist, so they 404 on every real share — a publish always passes the
real `--base-url`.

## Publish it

The site lives on the orphan branch `site-dist`, and GitHub Actions publishes
that branch to Pages.

```
python3 app/deploy_pages.py --base-url https://<you>.github.io/<repo>
```

That builds the payloads and the cards against your real origin, stamps the
social meta tags into a staged copy of `index.html`, commits it to `site-dist`
in a throwaway worktree, and prints the `git push` for you. It never pushes on
its own. One-off GitHub setup: Settings → Pages → Build and deployment →
Source → **GitHub Actions**.

## Record a clip

```
cd app/ci && npm install          # once, pulls puppeteer
node capture_episode.js --episode fdi-screening--e0 --gif
```

Needs `ffmpeg` on PATH. It serves `app/site` itself, walks the rounds, holds
on the roll call, and writes `.webm`, `.mp4` and optionally `.gif` into
`app/capture/`. `--mobile` records a phone frame, `--both` records both.

For a single frame instead of a clip:

```
node ci/shot.js "http://127.0.0.1:8000/#fdi-screening--e0" shot.png \
  --eval "EPB.applyTo(9999, true)"
```

## Checks

`app/ci/smoke.js` loads the player in a headless browser against a synthetic
episode (`app/ci/make_fixture.py`), drives it to the roll call and fails on any
console error or failed request. GitHub Actions runs both on every change to
`app/`.
