"""Download the 2024 europarty manifestos and extract plain text.

These documents are party-copyrighted. They are downloaded at runtime into data/manifestos/
(gitignored) and never committed. Each source produces two files: the original PDF or HTML,
and a .txt with the extracted text next to it.

Some groups genuinely have no 2024 election manifesto — PfE and ESN were founded after the
election, and ECR ran on national platforms. Where no document can be fetched we write a
`<key>_MISSING.txt` file recording the reason, so the build reports the gap instead of
failing. Roughly a fifth of the chamber sits in a group with no manifesto; that asymmetry
is a finding for later stages, not a bug.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup

from .paths import MANIFESTOS, ensure_dirs

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"


@dataclass
class Source:
    key: str          # file stem, also the party key used elsewhere
    party: str        # human-readable name
    url: str | None   # None means we already know there is nothing to fetch
    kind: str         # "pdf" or "html"
    note: str = ""


SOURCES: list[Source] = [
    Source("PES", "Party of European Socialists (S&D)",
           "https://pes.eu/wp-content/uploads/2024/03/2024_PES_Manifesto_EN.pdf", "pdf",
           "2024 European election manifesto"),
    Source("GREENS", "European Green Party (Greens/EFA)",
           "https://www.datocms-assets.com/87481/1713876249-manifesto_2024.pdf", "pdf",
           "2024 European election manifesto"),
    Source("LEFT", "Party of the European Left (The Left)",
           "https://www.european-left.org/wp-content/uploads/2024/03/2024-Manifesto-English-European-Left.pdf", "pdf",
           "2024 European election manifesto"),
    Source("EPP", "European People's Party (EPP)",
           "https://www.epp.eu/files/uploads/2024/03/Manifesto_2024.pdf", "pdf",
           "2024 European election manifesto"),
    Source("ALDE", "ALDE Party (Renew Europe)",
           "https://www.aldeparty.eu/web/content/16745"
           "?unique=7d15e2d8b2c98c4ec639829e93565373051e87ce&download=true", "pdf",
           "2024 manifesto 'Your Europe, Your Freedom'. The URL carries a content hash; "
           "if it 404s, re-scrape from https://www.aldeparty.eu/vision-manifestos"),
    # The ECR Party's own copy sits on a Google Drive link that is not anonymously
    # downloadable, and ecrparty.eu hosts no mirror. This is a third-party mirror of the
    # same adopted document (internal PDF title: "ECR Party 240424 Manifesto - Final approved").
    Source("ECR", "European Conservatives and Reformists Party (ECR)",
           "https://www.europaportalen.se/sites/default/files/dokument/ECR%20valmanifest%202024.pdf", "pdf",
           "2024 manifesto, fetched from a third-party mirror (official copy is Drive-gated)"),
    # The ECR manifesto is only four pages. The parliamentary group's own priorities paper is
    # a different document type but a far richer grounding text, so we keep both.
    Source("ECR_GROUP_PRIORITIES", "ECR Group priorities 2024-2029 (supplementary)",
           "https://ecrgroup.eu/files/EN_ECR-Priorities_2024-2029.pdf", "pdf",
           "group priorities paper, not an election manifesto"),
    # PfE was founded after the 2024 election. Its founding programme exists only as a web page.
    Source("PFE", "Patriots for Europe (PfE)",
           "https://patriots.eu/manifesto/", "html",
           "post-election founding programme, HTML only, no PDF exists"),
    # ESN likewise. Its site has no PDF at all and the programme page is very short; the APPF
    # registry holds only statutes and a scanned Declaration on Values with no text layer.
    Source("ESN", "Europe of Sovereign Nations (ESN)",
           "https://esn-party.eu/what-we-stand-for/political-program/", "html",
           "short web-only political programme; no founding document PDF exists"),
]

# Minimum sizes below which we treat a download as junk (an error page, a redirect stub).
MIN_PDF_BYTES = 20_000
MIN_TEXT_CHARS = 1_500


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en"})
    return s


def _write_missing(source: Source, reason: str) -> None:
    ensure_dirs()
    (MANIFESTOS / f"{source.key}_MISSING.txt").write_text(
        f"{source.party}\nkey: {source.key}\nurl: {source.url or '(none known)'}\n"
        f"reason: {reason}\n",
        encoding="utf-8",
    )


def _pdf_to_text(path) -> str:
    import pdfplumber

    chunks: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            chunks.append(page.extract_text() or "")
    text = "\n".join(chunks)
    if len(text.strip()) < MIN_TEXT_CHARS:
        # Some PDFs extract better with pypdf's layout handling.
        from pypdf import PdfReader

        text = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = main.get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def fetch_one(source: Source, session: requests.Session, force: bool = False) -> tuple[str, str]:
    """Returns (status, detail). status is 'ok', 'cached' or 'missing'."""
    ensure_dirs()
    txt_path = MANIFESTOS / f"{source.key}.txt"
    missing_path = MANIFESTOS / f"{source.key}_MISSING.txt"
    ext = "pdf" if source.kind == "pdf" else "html"
    doc_path = MANIFESTOS / f"{source.key}.{ext}"

    if txt_path.exists() and txt_path.stat().st_size > MIN_TEXT_CHARS and not force:
        return "cached", f"{txt_path.name} ({txt_path.stat().st_size:,} chars)"

    if source.url is None:
        _write_missing(source, source.note or "no document exists")
        return "missing", source.note or "no document exists"

    try:
        resp = session.get(source.url, timeout=120)
    except requests.RequestException as exc:
        _write_missing(source, f"request failed: {exc}")
        return "missing", f"request failed: {exc}"

    if resp.status_code != 200:
        _write_missing(source, f"HTTP {resp.status_code}")
        return "missing", f"HTTP {resp.status_code}"

    content_type = resp.headers.get("Content-Type", "")
    if source.kind == "pdf":
        if not resp.content.startswith(b"%PDF") or len(resp.content) < MIN_PDF_BYTES:
            _write_missing(source, f"not a usable PDF (content-type {content_type}, {len(resp.content)} bytes)")
            return "missing", f"not a PDF ({content_type}, {len(resp.content)} bytes)"
        doc_path.write_bytes(resp.content)
        text = _pdf_to_text(doc_path)
    else:
        doc_path.write_text(resp.text, encoding="utf-8")
        text = _html_to_text(resp.text)

    if len(text) < MIN_TEXT_CHARS:
        _write_missing(source, f"downloaded but only {len(text)} chars of text extracted")
        return "missing", f"only {len(text)} chars extracted"

    txt_path.write_text(text, encoding="utf-8")
    if missing_path.exists():
        missing_path.unlink()
    return "ok", f"{txt_path.name} ({len(text):,} chars)"


def fetch_all(force: bool = False) -> dict[str, str]:
    session = _session()
    results: dict[str, str] = {}
    print("Manifestos:")
    for source in SOURCES:
        status, detail = fetch_one(source, session, force=force)
        results[source.key] = status
        marker = {"ok": "fetched", "cached": "cached ", "missing": "MISSING"}[status]
        print(f"  {source.key:<10} {marker}  {detail}")
    return results


def main() -> int:
    fetch_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
