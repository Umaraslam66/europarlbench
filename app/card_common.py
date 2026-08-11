#!/usr/bin/env python3
"""Shared drawing machinery for the site's social cards.

Everything here is generic: the palette the CSS mirrors, the vendored-font
loader, the seat layout the page and the cards must agree on, a few Pillow
helpers, and the base-URL rules. app/render_episode_cards.py draws the actual
cards on top of it.

The vendored fonts are .woff2, which Pillow cannot read. They are converted to
.ttf once into app/.fontcache/ (gitignored) with fontTools, and reconverted
only when the woff2 is newer than the cached ttf.

A real base URL is mandatory for a publish. Cards and stubs bake absolute og:
URLs, so building them against the placeholder origin would ship a site where
every og:image 404s. That is refused outright rather than warned about; the
rest of the site build is unaffected.

Nothing here writes to app/site/index.html. That file is tracked, and the
absolute og: URLs belong to one deploy, not to the source tree —
patch_index_head() exists for app/deploy_pages.py to call on the copy it has
already staged.
"""

from __future__ import annotations

import math
import os
import random
import re
from pathlib import Path

# ---------------------------------------------------------------- palette --
# ONE dict. The site's CSS custom properties, mirrored. Change here, and every
# card changes. Keep the keys in sync with app/site/css/app.css `:root`.
PALETTE = {
    "ink":       "#07080A",
    "ink2":      "#0B0D11",
    "panel":     "#0E1116",
    "text":      "#E9EAEE",
    "text2":     "#9AA1AC",
    "text3":     "#626974",
    "line":      "#1B1F26",
    "for":       "#37D6A6",
    "against":   "#FF4D77",
    "abstain":   "#8E8BFF",
    "dnv":       "#262B33",
    "gold":      "#F0C24B",
    "miss":      "#FFFFFF",
    # atmosphere
    "glow_warm": "#F0C24B",   # low-centre, under the arc
    "glow_cool": "#3E6E9E",   # faint, top of the frame
}

# The site's own words, used by the landing card and the social meta block.
SITE_TITLE = "EuroParlBench — the rapporteur game"
SITE_TAGLINE = ("The model chairs a real bill. Eight party groups push back. "
                "The chamber decides.")
SITE_DESC = ("One model is the rapporteur of a real EU bill. Eight party-group "
             "agents, grounded in real manifestos and voting records, push back "
             "in public and private channels — then a simulated 719-seat "
             "chamber votes on the final text.")

# Placeholder, and the ONE value card/stub generation refuses to run against.
# Pass --base-url or set EPB_BASE_URL to the real origin.
DEFAULT_BASE_URL = "https://example.invalid"

CARD_W, CARD_H = 1200, 630
LX = 64                      # left margin of the type column


# ------------------------------------------------------------ dependencies --

class MissingDeps(RuntimeError):
    pass


class PlaceholderBaseURL(RuntimeError):
    """Raised when cards/stubs would be built against the placeholder origin."""


def _require(mod: str):
    try:
        return __import__(mod)
    except ImportError as e:  # pragma: no cover - environment dependent
        raise MissingDeps(
            f"social cards need `{mod}`, which is not installed.\n"
            f"    pip install -r app/requirements.txt"
        ) from e


# ------------------------------------------------------------------ fonts --

FONT_FILES = {
    "serif":   "instrument-serif-400",
    "sans":    "archivo-400",
    "mono":    "ibm-plex-mono-400",
    "mono500": "ibm-plex-mono-500",
    "mono600": "ibm-plex-mono-600",
}


def _convert_woff2(src: Path, dst: Path) -> None:
    from fontTools.ttLib import TTFont
    dst.parent.mkdir(parents=True, exist_ok=True)
    f = TTFont(str(src))
    f.flavor = None                       # drop the woff2 wrapper -> plain ttf
    f.save(str(dst))


def ensure_ttf(fonts_dir: Path, cache: Path, stem: str, ext: bool = False) -> Path:
    """woff2 -> ttf, cached. Reconverts only when the source is newer."""
    name = f"{stem}-latin-ext" if ext else f"{stem}-latin"
    src = fonts_dir / f"{name}.woff2"
    if not src.exists():
        raise FileNotFoundError(f"missing vendored font {src}")
    dst = cache / f"{name}.ttf"
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        _require("brotli")                # woff2 payloads are brotli-compressed
        _convert_woff2(src, dst)
    return dst


class FontSet:
    """Loads the five faces we use, and falls back to the -latin-ext subset for
    any character the -latin subset does not carry."""

    def __init__(self, fonts_dir: Path, cache: Path):
        _require("fontTools")
        self.paths, self.paths_ext, self.cmaps = {}, {}, {}
        from fontTools.ttLib import TTFont
        for key, stem in FONT_FILES.items():
            self.paths[key] = ensure_ttf(fonts_dir, cache, stem, ext=False)
            self.paths_ext[key] = ensure_ttf(fonts_dir, cache, stem, ext=True)
            self.cmaps[key] = set(TTFont(str(self.paths[key])).getBestCmap())
        self._cache: dict[tuple, object] = {}

    def get(self, key: str, size: int, text: str = ""):
        """A PIL font for `key` at `size`, using the ext subset if `text` needs it."""
        from PIL import ImageFont
        ext = bool(text) and any(ord(c) not in self.cmaps[key] for c in text
                                 if c not in " \n\t")
        ck = (key, size, ext)
        if ck not in self._cache:
            src = self.paths_ext[key] if ext else self.paths[key]
            self._cache[ck] = ImageFont.truetype(str(src), size)
        return self._cache[ck]


# ------------------------------------------------------------ seat geometry --

def seat_layout(n: int) -> dict:
    """Faithful port of `seatLayout()` in app/site/js/episode.js — the card and
    the page must agree seat for seat."""
    rows = max(8, min(17, round(math.sqrt(n) / 2.1)))
    r0, r1 = 0.44, 1.0
    radii = [r0 + (r1 - r0) * (i / (rows - 1)) for i in range(rows)]
    total = sum(radii)
    raw = [(n * r) / total for r in radii]
    counts = [max(1, math.floor(x)) for x in raw]

    deficit = n - sum(counts)
    order = sorted(((i, x - math.floor(x)) for i, x in enumerate(raw)),
                   key=lambda p: -p[1])
    k = 0
    while deficit > 0:
        counts[order[k % rows][0]] += 1
        k += 1
        deficit -= 1
    while deficit < 0:
        counts[counts.index(max(counts))] -= 1
        deficit += 1

    seats = []
    for i in range(rows):
        c = counts[i]
        for j in range(c):
            seats.append((0.5 if c == 1 else (j + 0.5) / c, radii[i]))
    seats.sort(key=lambda s: (s[0], s[1]))

    gap_row = (r1 - r0) / (rows - 1)
    gap_arc = (math.pi * r0) / counts[0]
    return {"seats": seats, "counts": counts, "r0": r0,
            "dot": 0.395 * min(gap_row, gap_arc)}


# --------------------------------------------------------------- drawing ----

def hexc(h: str, alpha: int = 255) -> tuple:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def radial(size, colour, radius, centre, strength):
    """A soft radial glow, built small and scaled up (cheap and smooth)."""
    from PIL import Image
    small = 96
    g = Image.new("L", (small, small), 0)
    px = g.load()
    cx, cy = small / 2, small / 2
    for y in range(small):
        for x in range(small):
            d = math.hypot(x - cx, y - cy) / (small / 2)
            if d < 1:
                v = (1 - d) ** 2.4
                px[x, y] = int(255 * v * strength)
    w, h = size
    box = int(radius * 2)
    g = g.resize((box, box), Image.BICUBIC)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    tint = Image.new("RGBA", (box, box), hexc(colour, 255))
    layer.paste(tint, (int(centre[0] - radius), int(centre[1] - radius)), g)
    return layer


def grain(size, seed=7, opacity=8, levels=3, div=2):
    """Film grain: coarse noise, upscaled, composited very low.

    The alpha is deliberately posterised to `levels` steps and the noise is
    generated at 1/`div` scale. Both are compression decisions — full-entropy
    per-pixel grain triples the PNG for no visible gain.
    """
    from PIL import Image
    w, h = size
    rnd = random.Random(seed)
    small = (w // div, h // div)
    noise = Image.frombytes(
        "L", small, bytes(rnd.getrandbits(8) for _ in range(small[0] * small[1])))
    noise = noise.resize((w, h), Image.BILINEAR)
    step = max(1, opacity // levels)
    out = Image.new("RGBA", (w, h), (198, 208, 224, 255))
    out.putalpha(noise.point(
        lambda v: min(opacity, round(abs(v - 128) / 128 * opacity / step) * step)))
    return out


def draw_tracked(draw, xy, text, font, fill, tracking=0.0):
    """Pillow has no letter-spacing. Draw char by char."""
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += draw.textlength(ch, font=font) + tracking
    return x - tracking


def tracked_width(draw, text, font, tracking=0.0):
    if not text:
        return 0.0
    return sum(draw.textlength(c, font=font) for c in text) + tracking * (len(text) - 1)


def wrap(draw, text, font, max_w):
    """Greedy word wrap measured with the real font."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and draw.textlength(trial, font=font) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def save_png(img, path: Path):
    """Palette-quantise. MAXCOVERAGE, not MEDIANCUT: median-cut weights by pixel
    count, so on a card that is almost all green it throws away the red and the
    amber and the little legend swatches come out beige. Coverage keeps rare but
    distinct hues — and happens to halve the file too."""
    from PIL import Image
    q = img.quantize(colors=224, method=Image.MAXCOVERAGE, dither=Image.NONE)
    q.save(path, optimize=True)


# ------------------------------------------------------- social meta block --

def esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


HEAD_TAGS = """<meta property="og:type" content="website">
<meta property="og:site_name" content="EuroParlBench">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="{base}/">
<meta property="og:image" content="{base}/og/default.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{desc}">
<meta name="twitter:image" content="{base}/og/default.png">"""

_HEAD_BLOCK_RE = re.compile(
    r"\n?<!-- social -->.*?<!-- /social -->\n?", re.S)


def patch_index_head(index_html: Path, base_url: str) -> bool:
    """Stamp one deploy's absolute social URLs into a BUILT index.html.

    Surgical: replaces (or inserts) the one `<!-- social -->` block inside
    <head> and touches nothing else. Returns False if the file is not there or
    has no anchor to insert at.

    Call this on a staged copy only — app/deploy_pages.py runs it against the
    site it has already copied into its throwaway worktree. Pointing it at
    app/site/index.html rewrites a tracked file.
    """
    if not index_html.exists():
        return False
    text = index_html.read_text(encoding="utf-8")
    block = ("\n<!-- social -->\n"
             + HEAD_TAGS.format(base=base_url, title=esc(SITE_TITLE),
                                desc=esc(SITE_DESC))
             + "\n<!-- /social -->\n")
    if _HEAD_BLOCK_RE.search(text):
        new = _HEAD_BLOCK_RE.sub(block, text, count=1)
    else:
        anchor = '<meta name="color-scheme" content="dark">'
        if anchor not in text:
            return False
        new = text.replace(anchor, anchor + block, 1)
    if new != text:
        index_html.write_text(new, encoding="utf-8")
    return True


# ----------------------------------------------------------- the base URL --

PLACEHOLDER_MSG = (
    f"refusing to build social cards: base URL is still the placeholder "
    f"{DEFAULT_BASE_URL}.\n"
    "    Every og:image and canonical link would point at a host that does "
    "not exist,\n"
    "    so a card built now would 404 on every share.\n"
    "    Fix: pass --base-url https://<you>.github.io/<repo> or set "
    "EPB_BASE_URL, then rebuild.\n"
    "    The rest of the site build is unaffected."
)


def check_base_url(url: str) -> str:
    """Hard stop on the placeholder origin. Cards and stubs only — the site
    itself builds fine without them, a card with a dead og:image does not."""
    url = (url or "").rstrip("/")
    if not url or url == DEFAULT_BASE_URL:
        raise PlaceholderBaseURL(PLACEHOLDER_MSG)
    return url


def resolve_base_url(cli: str | None) -> str:
    return check_base_url(cli or os.environ.get("EPB_BASE_URL")
                          or DEFAULT_BASE_URL)
