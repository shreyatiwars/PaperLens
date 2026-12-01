"""PDF ingestion: PDF file -> Paper (ordered text blocks tagged with page and section).

The pipeline per PDF:
1. PyMuPDF gives us text *blocks* (roughly paragraphs) per page, in content-stream
   order, which for most two-column papers is the correct reading order.
2. Each block is checked for a section heading ("3.1 Attention", "Abstract", ...).
   A heading updates the current section; everything after it is tagged with it.
3. Noise (page numbers, arXiv side stamps) is dropped and text is cleaned
   (ligatures, hyphenation across line breaks, whitespace).

Heading detection is a heuristic. It is wrong sometimes, and that is acceptable:
a wrong section label only weakens `get_section`; it never loses text.
"""

import re
import unicodedata
from pathlib import Path

import pymupdf

from paperlens.models import Paper, TextBlock

PREAMBLE = "Preamble"  # section name for text before the first detected heading

KNOWN_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "method",
    "methods",
    "methodology",
    "approach",
    "experiments",
    "experimental setup",
    "results",
    "evaluation",
    "discussion",
    "limitations",
    "conclusion",
    "conclusions",
    "future work",
    "acknowledgments",
    "acknowledgements",
    "references",
    "bibliography",
    "appendix",
}

# "3 Model", "3.1 Scaled Dot-Product Attention", "4.2.1. Setup", "IV. RESULTS"
_NUMBERED_HEADING = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,4}\.)\s+([A-Z][^\n]{0,80})$"
)
_ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}", re.IGNORECASE)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_WHITESPACE = re.compile(r"\s+")
_MAX_HEADING_WORDS = 10


def slugify(name: str) -> str:
    """'Attention Is All You Need.pdf' stem -> 'attention-is-all-you-need'."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "paper"


def clean_text(text: str) -> str:
    """Normalize ligatures, re-join hyphenated line breaks, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)  # 'ﬁ' -> 'fi'
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    return _WHITESPACE.sub(" ", text).strip()


def detect_heading(line: str) -> str | None:
    """Return the normalized heading if `line` looks like a section heading, else None."""
    line = _WHITESPACE.sub(" ", line).strip()
    if not line or len(line.split()) > _MAX_HEADING_WORDS or line.endswith((".", ",", ";")):
        return None

    bare = line.rstrip(":").lower()
    if bare in KNOWN_HEADINGS:
        return bare.title()

    match = _NUMBERED_HEADING.match(line)
    if match:
        heading_text = match.group(1)
        letters = sum(c.isalpha() for c in heading_text)
        # Mostly letters: rejects table rows such as "3 2.5 4.1 Avg"
        if letters >= 3 and letters / len(heading_text.replace(" ", "")) > 0.7:
            return line
    return None


def _is_noise(text: str) -> bool:
    if _ARXIV_STAMP.match(text):
        return True
    return sum(c.isalnum() for c in text) < 3  # page numbers, stray symbols


def extract_blocks(pages: list[list[str]]) -> list[TextBlock]:
    """Turn raw per-page text blocks into cleaned, section-tagged TextBlocks.

    Kept free of PDF I/O so the logic can be unit-tested with plain strings.
    """
    section = PREAMBLE
    blocks: list[TextBlock] = []
    for page_number, raw_blocks in enumerate(pages, start=1):
        for raw in raw_blocks:
            raw = raw.strip()
            if not raw or _is_noise(raw):
                continue
            first_line, _, rest = raw.partition("\n")
            heading = detect_heading(first_line)
            if heading:
                section = heading
                raw = rest  # heading may share a block with the paragraph below it
            text = clean_text(raw)
            if text and not _is_noise(text):
                blocks.append(TextBlock(text=text, page=page_number, section=section))
    return blocks


def _guess_title(doc: pymupdf.Document, pages: list[list[str]], fallback: str) -> str:
    meta_title = (doc.metadata or {}).get("title", "").strip()
    if len(meta_title) > 5 and not meta_title.lower().startswith(("microsoft word", "untitled")):
        return meta_title
    for raw in pages[0] if pages else []:
        first_line = raw.strip().split("\n", 1)[0].strip()
        if first_line and not _is_noise(first_line):
            return first_line
    return fallback


def load_pdf(path: str | Path) -> Paper:
    path = Path(path)
    with pymupdf.open(path) as doc:
        pages = [
            [b[4] for b in page.get_text("blocks") if b[6] == 0]  # b[6] == 0 -> text, not image
            for page in doc
        ]
        title = _guess_title(doc, pages, fallback=path.stem)
    return Paper(
        paper_id=slugify(path.stem),
        title=title,
        source_path=str(path),
        num_pages=len(pages),
        blocks=extract_blocks(pages),
    )


def load_papers(directory: str | Path) -> list[Paper]:
    """Load every PDF in `directory` (sorted, so paper order is deterministic)."""
    paths = sorted(Path(directory).glob("*.pdf"))
    papers = [load_pdf(p) for p in paths]
    ids = [p.paper_id for p in papers]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate paper ids from filenames: {sorted(duplicates)}")
    return papers
