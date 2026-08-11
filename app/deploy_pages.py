#!/usr/bin/env python3
"""Prepare a GitHub Pages deploy of app/site/ on the orphan branch `site-dist`.

Why this exists
---------------
The site's data layer is derived: app/export_episodes.py turns the committed
episode records into player payloads, and app/render_episode_cards.py draws the
social cards. Neither output is tracked. So the site is built here and only the
built bytes are shipped to a branch that GitHub Pages publishes.

What it does
------------
1. Runs the exporter and the card renderer so app/site/ is complete.
2. Copies app/site/ into a throwaway git worktree of the orphan branch
   `site-dist`, stamps the base URL into that copy's social meta tags, adds
   .nojekyll, commits, and stops. The stamping happens on the copy only:
   app/site/index.html is tracked and keeps the placeholder origin.
3. Prints the exact `git push` you would run. It does not push unless you
   pass --push, and even then it asks first unless you also pass --yes.

It never checks out a branch in your working directory, never touches your
index, and removes its worktree in a finally block even if something fails.

    python3 app/deploy_pages.py --base-url https://user.github.io/eu-bench
    python3 app/deploy_pages.py --base-url ... --push --yes
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SITE = HERE / "site"
EXPORTER = HERE / "export_episodes.py"
CARDS = HERE / "render_episode_cards.py"
MOMENT_CARDS = HERE / "render_moment_cards.py"

BRANCH = "site-dist"

# Parts the build produces. Missing optional parts are a warning, not a
# failure -- they come from the card step, which is cosmetic.
REQUIRED = ["index.html", "css", "js", "fonts", "data"]
OPTIONAL = ["og", "e", "og/m", "m"]

LOCK_RETRIES = 8
LOCK_SLEEP = 1.5


def log(msg: str = "") -> None:
    print(msg, flush=True)


def die(msg: str) -> None:
    print(f"\nSTOP: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(2)


# ------------------------------------------------------------------- git --


def git(*args: str, cwd: Path | None = None, check: bool = True,
        capture: bool = True) -> subprocess.CompletedProcess:
    """Run git, retrying when another process is holding index.lock."""
    last: subprocess.CompletedProcess | None = None
    for attempt in range(LOCK_RETRIES):
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd or ROOT),
            text=True,
            capture_output=capture,
        )
        if proc.returncode == 0:
            return proc
        blob = f"{proc.stdout or ''}{proc.stderr or ''}"
        contended = (
            "index.lock" in blob
            or "Unable to create" in blob
            or "another git process" in blob.lower()
        )
        last = proc
        if not contended:
            break
        wait = LOCK_SLEEP * (attempt + 1)
        log(f"  git is locked by another process, retrying in {wait:.0f}s "
            f"({attempt + 1}/{LOCK_RETRIES})")
        time.sleep(wait)
    if check:
        assert last is not None
        die(f"git {' '.join(args)} failed:\n{last.stdout}\n{last.stderr}")
    assert last is not None
    return last


def git_out(*args: str, cwd: Path | None = None) -> str:
    return git(*args, cwd=cwd).stdout.strip()


def branch_exists(name: str) -> bool:
    return git("show-ref", "--verify", "--quiet", f"refs/heads/{name}",
               check=False).returncode == 0


def worktree_paths_for(name: str) -> list[str]:
    """Existing worktree directories checked out on `name` (usually none)."""
    out = git_out("worktree", "list", "--porcelain")
    paths: list[str] = []
    current = None
    for line in out.splitlines():
        if line.startswith("worktree "):
            current = line[len("worktree "):]
        elif line == f"branch refs/heads/{name}" and current:
            paths.append(current)
    return paths


# ------------------------------------------------------------------ build --


def load_card_common():
    """The shared card machinery, importable from app/ whatever the cwd is."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import card_common
    return card_common


def placeholder_base_url() -> str:
    """The one placeholder origin, read from card_common so it is defined once."""
    try:
        return load_card_common().DEFAULT_BASE_URL
    except Exception:                                        # noqa: BLE001
        return "https://example.invalid"


def run_build(base_url: str) -> None:
    """Build app/site/data, app/site/e and app/site/og.

    The base URL has to reach both steps so absolute og: URLs are right. A
    failure in either blocks the deploy: shipping pages with placeholder og:
    URLs breaks every share preview, which is what this script exists to
    prevent.
    """
    env = dict(os.environ, EPB_BASE_URL=base_url)
    for script in (EXPORTER, CARDS, MOMENT_CARDS):
        if not script.exists():
            die(f"{script} is missing; nothing was deployed")
        cmd = [sys.executable, str(script), "--base-url", base_url]
        log(f"  $ {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if proc.returncode != 0:
            die(f"{script.name} exited {proc.returncode}; nothing was deployed")


def check_site() -> None:
    missing = [p for p in REQUIRED if not (SITE / p).exists()]
    if missing:
        die(f"app/site/ is missing {', '.join(missing)} after the build")
    absent = [p for p in OPTIONAL if not (SITE / p).exists()]
    if absent:
        log(f"  ! app/site/{{{', '.join(absent)}}} not present -- social cards "
            f"and per-episode share pages will be missing from this deploy.")


def dir_stats(path: Path) -> tuple[int, int]:
    files = bytes_ = 0
    for p in path.rglob("*"):
        if p.is_file():
            files += 1
            bytes_ += p.stat().st_size
    return files, bytes_


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def size_summary(path: Path) -> None:
    total_files, total_bytes = dir_stats(path)
    log("")
    log(f"  {'what':<16} {'files':>7}  {'size':>10}")
    log(f"  {'-' * 16} {'-' * 7}  {'-' * 10}")
    for child in sorted(path.iterdir(), key=lambda p: p.name):
        if child.name == ".git":
            continue
        if child.is_dir():
            f, b = dir_stats(child)
        else:
            f, b = 1, child.stat().st_size
        log(f"  {child.name + '/' if child.is_dir() else child.name:<16} "
            f"{f:>7}  {human(b):>10}")
    log(f"  {'-' * 16} {'-' * 7}  {'-' * 10}")
    log(f"  {'total':<16} {total_files:>7}  {human(total_bytes):>10}")


# ----------------------------------------------------------------- deploy --


def copy_site_into(worktree: Path) -> None:
    """Replace the worktree contents with a fresh copy of app/site/."""
    for child in worktree.iterdir():
        if child.name == ".git":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    for child in sorted(SITE.iterdir()):
        if child.name in {".git", ".gitignore", ".DS_Store"}:
            continue
        dest = worktree / child.name
        if child.is_dir():
            shutil.copytree(child, dest, ignore=shutil.ignore_patterns(".DS_Store"))
        else:
            shutil.copy2(child, dest)
    # GitHub Pages runs Jekyll by default, which silently drops paths starting
    # with an underscore. This switches that off.
    (worktree / ".nojekyll").write_text("", encoding="utf-8")
    # site-dist is an orphan branch, and GitHub evaluates push-event workflow
    # triggers from the PUSHED commit's tree — so the deploy workflow must
    # travel inside the branch it deploys, or a push there triggers nothing.
    # (Found the hard way on first publish.)
    wf = ROOT / ".github" / "workflows" / "pages.yml"
    if wf.exists():
        dest = worktree / ".github" / "workflows"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wf, dest / "pages.yml")
    else:
        log("  ! .github/workflows/pages.yml is missing, so a push to "
            "site-dist will not trigger a deploy.")


def stamp_meta(worktree: Path, base_url: str) -> None:
    """Bake this deploy's absolute og:/twitter: URLs into the staged index.html.

    Here, and nowhere else. The URLs belong to one deploy, so the tracked
    app/site/index.html keeps the placeholder and only the copy about to be
    published gets the real origin.
    """
    try:
        card_common = load_card_common()
    except Exception as e:                                   # noqa: BLE001
        log(f"  ! card_common would not import ({e}); the published index.html "
            f"keeps the placeholder social URLs and every share preview 404s")
        return
    if card_common.patch_index_head(worktree / "index.html", base_url):
        log(f"  social meta stamped in index.html with {base_url}")
    else:
        log("  ! no <!-- social --> block and no anchor in index.html; the "
            "published page keeps whatever social URLs it shipped with")


def add_worktree(tmp: Path) -> None:
    if branch_exists(BRANCH):
        existing = worktree_paths_for(BRANCH)
        if existing:
            die(f"branch {BRANCH} is already checked out at {existing[0]}. "
                f"Remove that worktree first: git worktree remove {existing[0]}")
        log(f"  reusing existing branch {BRANCH}")
        git("worktree", "add", str(tmp), BRANCH)
    else:
        log(f"  creating orphan branch {BRANCH}")
        git("worktree", "add", "--orphan", "-b", BRANCH, str(tmp))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--base-url",
        default=os.environ.get("EPB_BASE_URL"),
        help="Absolute public URL the site will live at, e.g. "
             "https://user.github.io/eu-bench (or set EPB_BASE_URL). Required.",
    )
    ap.add_argument("--push", action="store_true",
                    help="Actually push site-dist. Off by default.")
    ap.add_argument("--yes", action="store_true",
                    help="Skip the confirmation prompt when pushing.")
    ap.add_argument("--remote", default="origin", help="Remote to push to.")
    ap.add_argument("--skip-export", action="store_true",
                    help="Deploy app/site/ exactly as it is on disk. Only use "
                         "this if you just ran the build yourself.")
    args = ap.parse_args()

    if not args.base_url:
        ap.error("--base-url is required (or set EPB_BASE_URL). It has to be "
                 "the real public URL, or the social-card links will be wrong.")
    base_url = args.base_url.rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        ap.error(f"--base-url must be absolute, got {args.base_url!r}")
    if base_url == placeholder_base_url():
        ap.error("--base-url is still the placeholder from the docs. Cards and "
                 "share stubs refuse to build against it, so this deploy would "
                 "ship a site whose every og:image 404s. Use your real URL.")

    if not (ROOT / ".git").exists():
        die(f"{ROOT} is not a git repository")

    dirty_before = git_out("status", "--porcelain")
    source_sha = git_out("rev-parse", "HEAD")
    source_branch = git_out("rev-parse", "--abbrev-ref", "HEAD")

    log("=" * 68)
    log("EuroParlBench -> GitHub Pages")
    log("=" * 68)
    log(f"  base URL      {base_url}")
    log(f"  source        {source_branch} @ {source_sha[:12]}")
    log(f"  deploy branch {BRANCH}")
    log("")

    if args.skip_export:
        log("1/4  build ........ skipped (--skip-export)")
    else:
        log("1/4  building app/site/")
        run_build(base_url)
    check_site()

    log("")
    log("2/4  what would be published")
    size_summary(SITE)

    tmp = Path(tempfile.mkdtemp(prefix="epb-site-dist-"))
    # git worktree add insists on creating the directory itself.
    tmp.rmdir()
    created_worktree = False
    committed = False
    try:
        log("")
        log("3/4  staging into a temporary worktree")
        add_worktree(tmp)
        created_worktree = True
        log(f"  worktree at {tmp}")

        copy_site_into(tmp)
        stamp_meta(tmp, base_url)
        git("add", "-A", cwd=tmp)

        if not git("diff", "--cached", "--quiet", cwd=tmp, check=False).returncode:
            log("")
            log(f"  Nothing changed since the last {BRANCH} commit. "
                f"There is nothing to publish.")
            return 0

        message = (
            f"site: build from {source_branch} {source_sha[:12]}\n"
            f"\n"
            f"Source commit: {source_sha}\n"
            f"Base URL:      {base_url}\n"
            f"Built by:      app/deploy_pages.py\n"
        )
        git("commit", "-q", "-m", message, cwd=tmp)
        committed = True
        new_sha = git_out("rev-parse", "HEAD", cwd=tmp)
        log(f"  committed {new_sha[:12]} on {BRANCH}")

    finally:
        if created_worktree:
            git("worktree", "remove", "--force", str(tmp), check=False)
            git("worktree", "prune", check=False)
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)

    dirty_after = git_out("status", "--porcelain")
    if dirty_after != dirty_before:
        log("")
        log("  ! your working tree changed while this ran. That was probably "
            "another process, not this script -- it only writes inside "
            "app/site/ and its own worktree.")

    push_cmd = f"git push {args.remote} {BRANCH}"
    first_time = f"git push -u {args.remote} {BRANCH}"

    log("")
    log("4/4  publish")
    if not args.push:
        log("  Not pushed (default). Run this when you are ready:")
        log("")
        log(f"      {push_cmd}")
        log("")
        log("  The very first time, the branch is new:")
        log("")
        log(f"      {first_time}")
        log("")
        log("  One-off GitHub setup: Settings -> Pages -> Build and deployment")
        log("  -> Source -> GitHub Actions. Not 'Deploy from a branch'.")
        log("  After that, .github/workflows/pages.yml publishes every push")
        log(f"  to {BRANCH} on its own.")
        return 0

    if not args.yes:
        log(f"  About to run: {push_cmd}")
        try:
            answer = input("  This publishes the site. Type 'yes' to go: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"yes", "y"}:
            log("  Not pushed.")
            return 1

    log(f"  $ {push_cmd}")
    proc = git("push", args.remote, BRANCH, check=False, capture=False)
    if proc.returncode != 0:
        die(f"push failed. The commit is safe on the local {BRANCH} branch; "
            f"fix the remote and run: {push_cmd}")
    log("  pushed. Watch the deploy under the repo's Actions tab.")
    log(f"  Site: {base_url}")
    return 0 if committed else 0


if __name__ == "__main__":
    sys.exit(main())
