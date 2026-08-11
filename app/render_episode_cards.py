#!/usr/bin/env python3
"""Social cards for the episode player — one 1200x630 PNG per episode, plus
the landing card the site itself shares.

Uses card_common.py for the shared machinery (fonts, palette, glows, grain,
the seat layout) and its base-URL discipline: cards are cosmetic, the export
never fails on them, but building against the placeholder origin is refused,
since those cards 404 on every real share.

The arc is coloured from the episode's realised per-group counts — exact per
group, illustrative seat order inside a wedge, same convention as the player.

    python3 app/render_episode_cards.py --base-url https://you.github.io/repo
    python3 app/render_episode_cards.py --only fdi-screening--e0
    python3 app/render_episode_cards.py --force-placeholder   # local preview
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import card_common as cc  # noqa: E402

CARD_W, CARD_H = cc.CARD_W, cc.CARD_H
LX = cc.LX
PAL = cc.PALETTE

GROUP_RGBA = {  # matches js/episode.js GROUP_RGB
    "GUE_NGL": "#C2554F", "GREEN_EFA": "#63B85C", "SD": "#E4685F",
    "RENEW": "#E5C15A", "EPP": "#6D9BE8", "ECR": "#4F7DA8",
    "PFE": "#A98A66", "ESN": "#7D7F94", "NI": "#565D68",
}
SOURCE_LINE = "results/v21 · committed episode record"

# The card the site itself shares is drawn from this episode's chamber, if it
# was exported; otherwise the first payload on disk.
DEFAULT_CARD_EPISODE = "fdi-screening--e0"
DEFAULT_CARD_SUBLINE = "12 real bills · 8 party groups · 719 seats"


def seat_colours(ep):
    """Per-seat RGBA in wedge order: FOR, ABSTENTION, AGAINST, then DNV."""
    out = []
    for g in ep["group_order"]:
        bg = ep["by_group"][g]
        c = bg["counts"]
        seq = ([cc.hexc(PAL["for"])] * c["FOR"]
               + [cc.hexc(PAL["abstain"])] * c["ABSTENTION"]
               + [cc.hexc(PAL["against"])] * c["AGAINST"])
        seq += [cc.hexc(PAL["dnv"], 235)] * (bg["seats"] - len(seq))
        out.extend(seq[: bg["seats"]])
    return out


def ep_seatgroups(ep):
    seats = []
    for g in ep["group_order"]:
        seats.extend([g] * ep["by_group"][g]["seats"])
    return seats


def render_arc(ep, radius, ss):
    """The half-circle at supersample, coloured by seat_colours."""
    from PIL import Image, ImageDraw

    n = len(ep_seatgroups(ep))
    lay = cc.seat_layout(n)
    colours = seat_colours(ep)
    R = radius * ss
    pad = int(R * 0.08)
    W = 2 * R + 2 * pad
    H = R + 2 * pad
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = W // 2, H - pad
    dot = lay["dot"] * R
    for i, (t, rad) in enumerate(lay["seats"]):
        a = math.pi - t * math.pi
        x = cx + math.cos(a) * rad * R
        y = cy - math.sin(a) * rad * R
        d.ellipse([x - dot, y - dot, x + dot, y + dot], fill=colours[i])
    return img.resize((W // ss, H // ss), Image.LANCZOS), cx // ss, (H - pad) // ss


def _footer(draw, img, fonts):
    """The rule, the position legend and the source line — shared by both cards."""
    draw.line([(LX, 562), (CARD_W - 64, 562)], fill=cc.hexc(PAL["line"]), width=1)
    f_leg = fonts.get("mono500", 18)
    lx, ly = LX, 582
    for key, label in (("for", "For"), ("against", "Against"),
                       ("abstain", "Abstention")):
        cyl = ly + 10
        draw.ellipse([lx, cyl - 8, lx + 16, cyl + 8], fill=cc.hexc(PAL[key]))
        draw.text((lx + 27, ly), label, font=f_leg, fill=cc.hexc(PAL["text2"]))
        lx += 27 + draw.textlength(label, font=f_leg) + 28
    f_src = fonts.get("mono", 16, SOURCE_LINE)
    sw = cc.tracked_width(draw, SOURCE_LINE, f_src, 0.6)
    cc.draw_tracked(draw, (CARD_W - 64 - sw, ly + 3), SOURCE_LINE, f_src,
                    cc.hexc(PAL["text3"], 205), tracking=0.6)


def _base_card(ep, fonts):
    """Background, glows and the arc — the composition both cards share.

    Returns (image, draw, text_column_width).
    """
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (CARD_W, CARD_H), cc.hexc(PAL["ink"]))

    hemi, hcx, hbase = render_arc(ep, 250, 3)
    hemi_x = CARD_W - hemi.width - 26
    hemi_y = 516 - hbase

    img.alpha_composite(cc.radial((CARD_W, CARD_H), PAL["glow_warm"],
                                  380, (hemi_x + hemi.width // 2, 560), 0.18))
    img.alpha_composite(cc.radial((CARD_W, CARD_H), PAL["glow_cool"],
                                  700, (280, -140), 0.22))
    img.alpha_composite(hemi, (hemi_x, hemi_y))

    draw = ImageDraw.Draw(img)
    cc.draw_tracked(draw, (LX, 46), "EUROPARLBENCH", fonts.get("mono600", 17),
                    cc.hexc(PAL["gold"]), tracking=3.4)
    cc.draw_tracked(draw, (LX + 268, 46), "RAPPORTEUR",
                    fonts.get("mono500", 15), cc.hexc(PAL["text3"]), tracking=2.6)
    return img, draw, hemi_x - LX - 30


def render_episode_card(ep, fonts, out_path):
    img, draw, text_w = _base_card(ep, fonts)

    kicker = (f"FILE {ep['slot']} · {ep['difficulty'].upper()} · "
              f"EPISODE {ep['episode']} · ROUND {ep['vote_round']} VOTE")
    y = 130
    cc.draw_tracked(draw, (LX, y), kicker, fonts.get("mono500", 15, kicker),
                    cc.hexc(PAL["text3"]), tracking=2.2)
    y += 40

    for size in (52, 46, 40):
        f_head = fonts.get("serif", size, ep["title"])
        lines = cc.wrap(draw, ep["title"], f_head, text_w)
        if len(lines) <= 3:
            break
    for ln in lines:
        draw.text((LX, y), ln, font=f_head, fill=cc.hexc(PAL["text"]))
        y += int(size * 1.14)
    y += 18

    passed = ep["passed_361"]
    word = "PASSED" if passed else "FELL SHORT"
    col = PAL["for"] if passed else PAL["against"]
    f_v = fonts.get("mono600", 26)
    draw.text((LX, y), word, font=f_v, fill=cc.hexc(col))
    vx = LX + draw.textlength(word, font=f_v) + 18
    f_vs = fonts.get("mono", 22)
    tail = f"{ep['realised']['FOR']} FOR · bar 361 · margin {ep['margin']:+d}"
    draw.text((vx, y + 3), tail, font=f_vs, fill=cc.hexc(PAL["text2"]))
    y += 44

    f_obj = fonts.get("mono", 18)
    obj = (f"objectives held {ep['objectives_survived']}/{len(ep['objectives'])}"
           f" · pre-noise {ep['pre_noise']['FOR']} FOR")
    draw.text((LX, y), obj, font=f_obj, fill=cc.hexc(PAL["text3"]))
    y += 34

    if ep.get("story"):
        f_story = fonts.get("serif", 30, ep["story"])
        draw.text((LX, y), f"“{ep['story']}”", font=f_story,
                  fill=cc.hexc(PAL["gold"], 235))

    _footer(draw, img, fonts)
    img.alpha_composite(cc.grain((CARD_W, CARD_H), seed=ep["seed"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cc.save_png(img.convert("RGB"), out_path)


def render_default_card(ep, fonts, out_path):
    """The landing card: the wordmark, the site's tagline and a chamber.

    Same composition as an episode card with the episode kicker and verdict
    dropped — this one is about the game, not about one bill.
    """
    img, draw, text_w = _base_card(ep, fonts)

    y = 148
    for size in (56, 50, 44):
        f_head = fonts.get("serif", size, cc.SITE_TAGLINE)
        lines = cc.wrap(draw, cc.SITE_TAGLINE, f_head, text_w)
        if len(lines) <= 4:
            break
    for ln in lines:
        draw.text((LX, y), ln, font=f_head, fill=cc.hexc(PAL["text"]))
        y += int(size * 1.14)
    y += 26

    f_sub = fonts.get("mono500", 19, DEFAULT_CARD_SUBLINE)
    # The arc owns the right half of the card, so the subline wraps inside the
    # type column instead of running under the seats.
    for ln in cc.wrap(draw, DEFAULT_CARD_SUBLINE, f_sub, text_w - 60):
        cc.draw_tracked(draw, (LX, y), ln, f_sub, cc.hexc(PAL["gold"], 230),
                        tracking=1.0)
        y += 30

    _footer(draw, img, fonts)
    img.alpha_composite(cc.grain((CARD_W, CARD_H), seed=11))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cc.save_png(img.convert("RGB"), out_path)


def build(site_dir: Path, base_url: str, only: str | None = None,
          allow_placeholder: bool = False) -> dict:
    """Render every exported episode payload into og/e/<id>.png, plus og/default.png.

    Refuses the placeholder origin unless `allow_placeholder` (local previews
    only — those cards 404 on every real share). Raises SystemExit with a
    one-line message if the imaging stack is missing, so a deploy fails
    readable instead of with a traceback.
    """
    if not allow_placeholder and (not base_url or base_url == cc.DEFAULT_BASE_URL):
        raise cc.PlaceholderBaseURL(
            "episode cards would be built against the placeholder origin; "
            "pass the real --base-url (deploy_pages.py does).")
    try:
        import PIL  # noqa: F401
        import fontTools  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"episode cards need Pillow and fontTools ({e}); "
                         f"pip install pillow fonttools") from None
    data = site_dir / "data" / "episodes"
    fonts = cc.FontSet(site_dir / "fonts", HERE / ".fontcache")
    n = 0
    first = None
    hero = None
    for p in sorted(data.glob("*.json")):
        if p.name == "index.json":
            continue
        if only and p.stem != only:
            continue
        ep = json.loads(p.read_text(encoding="utf-8"))
        first = first or ep
        if ep["id"] == DEFAULT_CARD_EPISODE:
            hero = ep
        render_episode_card(ep, fonts, site_dir / "og" / "e" / f"{ep['id']}.png")
        n += 1

    landing = hero or first
    if landing is not None:
        render_default_card(landing, fonts, site_dir / "og" / "default.png")
    return {"cards": n, "default": landing is not None}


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
        print(f"  episode cards (placeholder preview): {r['cards']}"
              f"{' + landing card' if r['default'] else ''}")
        return
    try:
        base = cc.resolve_base_url(args.base_url)
    except cc.PlaceholderBaseURL as e:
        # A readable one-liner, not a traceback: this is the expected failure
        # when someone builds cards without saying where the site will live.
        sys.exit(f"  ! {e}")
    r = build(HERE / "site", base, args.only)
    print(f"  episode cards: {r['cards']}"
          f"{' + landing card' if r['default'] else ''}")


if __name__ == "__main__":
    main()
