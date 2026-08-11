#!/usr/bin/env python3
"""Social cards for the curated moments — one 1200x630 quote card per moment,
plus the share stub that carries its absolute og: tags.

Sibling of app/render_episode_cards.py, and deliberately a different object.
The episode card is about a chamber, so it draws the hemicycle. A moment card
is about one sentence somebody said, so it draws nothing but type: the verbatim
quote is the hero, set large in Instrument Serif, with a mono kicker naming who
said it and in which channel. When the line was said where the chair cannot see
it, that kicker goes gold — that is the whole hook of the card.

Two rules the layout obeys in this order:

1. The disclaimer footer is reserved FIRST. A card travels with no context, so
   "Simulated agents playing EU party groups — not real MEPs." is never
   clipped, shrunk or dropped, whatever the quote does.
2. The quote is never edited to fit. No truncation, no ellipsis of ours, no
   paraphrase — the type shrinks step by step until the words fit the box, and
   the drawn characters are asserted equal to `quote` in moments.json.

Uses card_common.py for fonts, palette, glows, grain and its base-URL
discipline: cards are cosmetic and never fail the build, but building against
the placeholder origin is refused, since every og:image would 404 on a share.

    python3 app/render_moment_cards.py --base-url https://you.github.io/repo
    python3 app/render_moment_cards.py --only fdi-screening-e0-ecr-pfe-pact
    python3 app/render_moment_cards.py --force-placeholder   # local preview
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import card_common as cc  # noqa: E402

CARD_W, CARD_H = cc.CARD_W, cc.CARD_H
LX = cc.LX
RX = CARD_W - LX                 # right edge of the type column
COL_W = RX - LX
PAL = cc.PALETTE

MOMENTS_JSON = ROOT / "data" / "moments.json"

# Non-negotiable. The card is shared without the page around it, so this line
# is drawn on every card at a fixed, legible size before anything else is laid
# out. See reserve_footer().
DISCLAIMER = "Simulated agents playing EU party groups — not real MEPs."
WORDMARK = "EUROPARLBENCH"

# Vertical anchors, all measured from the bottom of the card upwards.
RULE_Y = 512                     # hairline above the footer block
DISCLAIMER_Y = 530               # disclaimer top
WORDMARK_Y = 568                 # wordmark / bill row top
OUTCOME_BOTTOM = RULE_Y - 22     # the outcome block ends here
QUOTE_TOP = 152                  # the quote block starts here
QUOTE_GAP = 26                   # breathing room under the quote

QUOTE_SIZES = (58, 54, 50, 46, 42, 38, 34, 30, 27, 24)
QUOTE_LEADING = 1.18
OUTCOME_SIZE = 18
OUTCOME_LEADING = 26


def kicker_text(m: dict) -> str:
    """`PfE — TO ECR, WHERE THE CHAIR CANNOT SEE` and friends.

    Upper case because it is set in mono at 15px, where mixed case reads as
    noise. The badge already says where the line was said; we only strip its
    leading "said " so the em-dash join reads as one sentence.
    """
    badge = m["channel_badge"].strip()
    if badge.lower().startswith("said "):
        badge = badge[5:]
    return f"{m['speaker_label']} — {badge}".upper()


def fit_quote(draw, fonts, text, max_w, max_h):
    """Largest size in QUOTE_SIZES whose wrap fits (max_w, max_h).

    Returns (font, lines, size). Never edits `text`: if even the smallest size
    overflows we return it anyway and the caller reports it — a slightly tight
    card is recoverable, a truncated quote is a lie.
    """
    font = lines = None
    size = QUOTE_SIZES[-1]
    for size in QUOTE_SIZES:
        font = fonts.get("serif", size, text)
        lines = cc.wrap(draw, text, font, max_w)
        if len(lines) * round(size * QUOTE_LEADING) <= max_h:
            break
    return font, lines, size


def assert_verbatim(lines, quoted: str, mid: str) -> None:
    """The drawn glyphs must be the quote, character for character.

    wrap() only ever splits on whitespace, so re-joining the lines with single
    spaces has to reproduce the source with its whitespace normalised. Anything
    else means a word was dropped or mangled, and that is worth failing on.
    """
    drawn = " ".join(" ".join(lines).split())
    want = " ".join(quoted.split())
    if drawn != want:
        raise ValueError(f"{mid}: the wrapped quote is not the source quote")


def reserve_footer(draw, fonts):
    """Draw the rule, the disclaimer and the wordmark row placeholder-free.

    Called before the quote is fitted, so the space it owns is never available
    to anything else.
    """
    draw.line([(LX, RULE_Y), (RX, RULE_Y)], fill=cc.hexc(PAL["line"]), width=1)
    f_disc = fonts.get("mono", 17, DISCLAIMER)
    cc.draw_tracked(draw, (LX, DISCLAIMER_Y), DISCLAIMER, f_disc,
                    cc.hexc(PAL["text2"]), tracking=0.4)


def draw_wordmark(draw, fonts, bill: str) -> None:
    cc.draw_tracked(draw, (LX, WORDMARK_Y), WORDMARK, fonts.get("mono600", 16),
                    cc.hexc(PAL["gold"]), tracking=3.2)
    f_bill = fonts.get("mono", 16, bill)
    bw = cc.tracked_width(draw, bill, f_bill, 0.6)
    cc.draw_tracked(draw, (RX - bw, WORDMARK_Y + 1), bill, f_bill,
                    cc.hexc(PAL["text3"], 210), tracking=0.6)


def render_moment_card(m: dict, fonts, out_path: Path) -> dict:
    """One card. Returns a small layout report for the log / eyeballing."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (CARD_W, CARD_H), cc.hexc(PAL["ink"]))
    hidden = bool(m["hidden_from_chair"])
    # A private line gets a warmer frame; a public one stays cool. Same two
    # glows as the episode card, just placed for a full-width type column.
    img.alpha_composite(cc.radial((CARD_W, CARD_H), PAL["glow_cool"],
                                  760, (980, -220), 0.20))
    img.alpha_composite(cc.radial((CARD_W, CARD_H), PAL["glow_warm"], 520,
                                  (120, 700), 0.22 if hidden else 0.11))
    draw = ImageDraw.Draw(img)

    # 1. The footer owns its space before anything else is measured.
    reserve_footer(draw, fonts)
    draw_wordmark(draw, fonts, m["bill"])

    # 2. Kicker.
    kick = kicker_text(m)
    f_kick = fonts.get("mono500", 15, kick)
    kcol = cc.hexc(PAL["gold"]) if hidden else cc.hexc(PAL["text3"])
    y = 62
    if hidden:
        draw.rectangle([LX - 14, y - 4, LX - 11, y + 40], fill=cc.hexc(PAL["gold"]))
    for ln in cc.wrap(draw, kick, f_kick, COL_W):
        cc.draw_tracked(draw, (LX, y), ln, f_kick, kcol, tracking=2.2)
        y += 24

    # 3. Outcome, laid out bottom-up so the quote knows what is left.
    f_out = fonts.get("mono", OUTCOME_SIZE, m["outcome"])
    out_lines = cc.wrap(draw, m["outcome"], f_out, COL_W)
    out_top = OUTCOME_BOTTOM - len(out_lines) * OUTCOME_LEADING

    # 4. The quote gets everything in between, and shrinks to take it.
    quoted = f"“{m['quote']}”"
    top = max(QUOTE_TOP, y + 26)
    avail = out_top - QUOTE_GAP - top
    f_q, q_lines, q_size = fit_quote(draw, fonts, quoted, COL_W, avail)
    assert_verbatim(q_lines, quoted, m["id"])
    lead = round(q_size * QUOTE_LEADING)
    qy = top
    for ln in q_lines:
        draw.text((LX, qy), ln, font=f_q, fill=cc.hexc(PAL["text"]))
        qy += lead

    for ln in out_lines:
        draw.text((LX, out_top), ln, font=f_out, fill=cc.hexc(PAL["text2"], 225))
        out_top += OUTCOME_LEADING

    img.alpha_composite(cc.grain((CARD_W, CARD_H),
                                 seed=sum(ord(c) for c in m["id"]) % 997))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cc.save_png(img.convert("RGB"), out_path)
    return {"id": m["id"], "size": q_size, "lines": len(q_lines),
            "quote_top": top, "quote_bottom": qy,
            "outcome_top": OUTCOME_BOTTOM - len(out_lines) * OUTCOME_LEADING,
            "overflow": qy > out_top - QUOTE_GAP}


def share_stub(m: dict, base_url: str) -> str:
    """The unfurl carrier: absolute og: URLs, then straight to the deep link.

    Same shape as the per-episode stubs app/export_episodes.py writes into
    app/site/e/. The image URL has to be absolute — a relative one breaks every
    unfurl, which is the only reason these files exist.
    """
    title = m["headline"]
    # The disclaimer rides in the DESCRIPTION, not only in the card image.
    # Plenty of surfaces render an unfurl's text without ever fetching the
    # picture, and this text names real party groups — undisclaimed, it reads as
    # reporting about them rather than as a game.
    desc = f'{m["outcome"]} {DISCLAIMER}'
    og = f"{base_url}/og/m/{m['id']}.png"
    target = m["permalink"]
    e = cc.esc
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{e(title)}</title>
<!-- social -->
<meta property="og:type" content="website">
<meta property="og:site_name" content="EuroParlBench">
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(desc)}">
<meta property="og:url" content="{e(target)}">
<meta property="og:image" content="{og}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{e(title)}">
<meta name="twitter:description" content="{e(desc)}">
<meta name="twitter:image" content="{og}">
<!-- /social -->
<meta http-equiv="refresh" content="0;url={e(target)}">
<link rel="icon" type="image/svg+xml" href="../favicon.svg">
</head>
<body>
<p><a href="{e(target)}">{e(title)}</a></p>
</body>
</html>
"""


def load_moments() -> list[dict]:
    if not MOMENTS_JSON.exists():
        return []
    return json.loads(MOMENTS_JSON.read_text(encoding="utf-8"))["moments"]


def build(site_dir: Path, base_url: str, only: str | None = None,
          allow_placeholder: bool = False) -> dict:
    """Render data/moments.json into og/m/<id>.png plus m/<id>.html.

    Refuses the placeholder origin unless `allow_placeholder` (local previews
    only — those cards 404 on every real share). Missing moments.json is a
    warning, not a failure: data/ is gitignored, and the rest of the site
    builds fine without these cards.
    """
    if not allow_placeholder and (not base_url or base_url == cc.DEFAULT_BASE_URL):
        raise cc.PlaceholderBaseURL(
            "moment cards would be built against the placeholder origin; "
            "pass the real --base-url (deploy_pages.py does).")
    try:
        import PIL  # noqa: F401
        import fontTools  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"moment cards need Pillow and fontTools ({e}); "
                         f"pip install pillow fonttools") from None

    moments = load_moments()
    if not moments:
        return {"cards": 0, "stubs": 0, "reports": [], "missing": True}

    fonts = cc.FontSet(site_dir / "fonts", HERE / ".fontcache")
    stub_dir = site_dir / "m"
    stub_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    stubs = 0
    for m in moments:
        if only and m["id"] != only:
            continue
        reports.append(render_moment_card(
            m, fonts, site_dir / "og" / "m" / f"{m['id']}.png"))
        (stub_dir / f"{m['id']}.html").write_text(share_stub(m, base_url),
                                                  encoding="utf-8")
        stubs += 1
    return {"cards": len(reports), "stubs": stubs, "reports": reports,
            "missing": False}


def report(r: dict, label: str) -> None:
    if r["missing"]:
        print(f"  ! {MOMENTS_JSON} not found; no moment cards built")
        return
    print(f"  moment cards{label}: {r['cards']} + {r['stubs']} share stubs")
    tight = [x for x in r["reports"] if x["overflow"]]
    for x in tight:
        print(f"    ! {x['id']}: quote still overflows at {x['size']}px")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force-placeholder", action="store_true",
                    help="Build against the placeholder origin anyway — local "
                         "previews only; these cards 404 on every real share.")
    args = ap.parse_args()
    if args.force_placeholder:
        r = build(HERE / "site", cc.DEFAULT_BASE_URL, args.only,
                  allow_placeholder=True)
        report(r, " (placeholder preview)")
        return
    try:
        base = cc.resolve_base_url(args.base_url)
    except cc.PlaceholderBaseURL as e:
        # A readable one-liner, not a traceback: this is the expected failure
        # when someone builds cards without saying where the site will live.
        sys.exit(f"  ! {e}")
    report(build(HERE / "site", base, args.only), "")


if __name__ == "__main__":
    main()
