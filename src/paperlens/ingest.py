"""PDF ingestion: PDF file -> Paper (ordered text blocks tagged with page and section).

The pipeline per PDF:
1. PyMuPDF gives us text *blocks* (roughly paragraphs) per page, in content-stream
   order, which for most two-column papers is the correct reading order. Each block
   keeps its lines with font size and boldness.
2. A block whose first line(s) look like a section heading -- by *text pattern*
   ("3.1 Attention", "Abstract", "A.2 Prompts") AND by *font* (bold or clearly
   larger than body text) -- starts a new section. Requiring both rejects numbered
   list items, figure labels and bibliography entries, which match the text pattern
   but are set in regular-weight or tiny type.
3. Noise (page numbers, arXiv side stamps) is dropped and text is cleaned
   (ligatures, hyphenation across line breaks, whitespace).

Heading detection is still a heuristic. A wrong section label only weakens
`get_section`; it never loses text (except that "References" is skipped at
chunking time, so a missed appendix heading after it hides that appendix).
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from paperlens.models import Paper, TextBlock

# MuPDF prints harmless parse warnings (e.g. odd colour spaces in figures) to stderr.
pymupdf.TOOLS.mupdf_display_errors(False)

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
    "appendices",
    "supplementary material",
    "supplementary materials",
    "supplementary information",
}

_NUMBER = r"(?:\d{1,2}(?:\.\d{1,2}){0,2}|[A-Z](?:\.\d{1,2}){0,2}|[IVX]{1,4})\.?"
# "3 Model", "3.1 Scaled Dot-Product Attention", "4.2.1. Setup", "IV. RESULTS", "A.2 Prompts"
_NUMBERED_HEADING = re.compile(rf"^{_NUMBER}\s+([A-Z][^\n]{{0,80}})$")
# A line that is only a section number: PyMuPDF often splits "1" and "Introduction".
_BARE_NUMBER = re.compile(rf"^{_NUMBER}$")
_APPENDIX = re.compile(r"^appendix\b", re.IGNORECASE)
_ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}", re.IGNORECASE)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_WHITESPACE = re.compile(r"\s+")
_BOLD_FONT = re.compile(r"bold|black|heavy|medi|semibold|cmbx", re.IGNORECASE)
_MAX_HEADING_WORDS = 10

# Font thresholds relative to the body-text size.
_MIN_HEADING_SIZE = 0.85  # headings are never much smaller than body text ...
_LARGE_SIZE = 1.15  # ... and are either bold or clearly larger


@dataclass(frozen=True)
class RawLine:
    text: str
    size: float = 10.0
    bold: bool = False


RawBlock = list[RawLine]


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
    """Text-only check: return the normalized heading if `line` reads like one, else None."""
    line = _WHITESPACE.sub(" ", line).strip()
    if not line or len(line.split()) > _MAX_HEADING_WORDS or line.endswith((".", ",", ";")):
        return None

    bare = line.rstrip(":").lower()
    if bare in KNOWN_HEADINGS:
        return bare.title()
    if _APPENDIX.match(line):
        return line.rstrip(":")

    match = _NUMBERED_HEADING.match(line)
    if match and not line.endswith(":"):  # "1. Identifying errors:" is a list item
        heading_text = match.group(1)
        letters = sum(c.isalpha() for c in heading_text)
        # Mostly letters: rejects table rows such as "3 2.5 4.1 Avg"
        if letters >= 3 and letters / len(heading_text.replace(" ", "")) > 0.7:
            return line
    return None


def body_font_size(pages: list[list[RawBlock]]) -> float:
    """Most common font size, weighted by characters: the size of the body text."""
    sizes: Counter[float] = Counter()
    for blocks in pages:
        for block in blocks:
            for line in block:
                sizes[round(line.size * 2) / 2] += len(line.text.strip())
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _heading_font(lines: list[RawLine], body_size: float) -> bool:
    size = min(line.size for line in lines)
    if size < _MIN_HEADING_SIZE * body_size:
        return False
    return all(line.bold for line in lines) or size >= _LARGE_SIZE * body_size


def match_heading(lines: list[RawLine], body_size: float) -> tuple[str | None, int]:
    """If the block starts with a heading, return (heading, number_of_lines_it_uses)."""
    if not lines:
        return None, 0
    candidate = lines[:1]
    if _BARE_NUMBER.match(lines[0].text.strip()) and len(lines) > 1:
        candidate = lines[:2]
    if not _heading_font(candidate, body_size):
        return None, 0
    heading = detect_heading(" ".join(line.text.strip() for line in candidate))
    return (heading, len(candidate)) if heading else (None, 0)


def _is_noise(text: str) -> bool:
    if _ARXIV_STAMP.match(text):
        return True
    return sum(c.isalnum() for c in text) < 3  # page numbers, stray symbols


def extract_blocks(pages: list[list[RawBlock]], body_size: float | None = None) -> list[TextBlock]:
    """Turn raw per-page blocks into cleaned, section-tagged TextBlocks.

    Kept free of PDF I/O so the logic can be unit-tested with hand-built lines.
    """
    body_size = body_size or body_font_size(pages)
    section = PREAMBLE
    blocks: list[TextBlock] = []
    for page_number, raw_blocks in enumerate(pages, start=1):
        for raw in raw_blocks:
            lines = [line for line in raw if line.text.strip()]
            if not lines or _is_noise(" ".join(line.text for line in lines)):
                continue
            heading, used = match_heading(lines, body_size)
            if heading:
                section = heading
                lines = lines[used:]  # the paragraph may share a block with its heading
            text = clean_text("\n".join(line.text for line in lines))
            if not text or _is_noise(text):
                continue
            prev = blocks[-1] if blocks else None
            if not heading and prev and prev.section == section:
                prev.text, text = _rejoin_split_word(prev.text, text)
                if not text:
                    continue
            blocks.append(TextBlock(text=text, page=page_number, section=section))
    return blocks


_TRAILING_FRAGMENT = re.compile(r"(\w)-$")
_LEADING_FRAGMENT = re.compile(r"^([a-z]\S*)\s*")


def _rejoin_split_word(prev: str, text: str) -> tuple[str, str]:
    """'... vast ma-' + 'jority of ...' -> '... vast majority' + 'of ...'.

    A paragraph continuing in the next column or page becomes a new block, so a word
    hyphenated at that break is split across blocks. Move the rest of the word back.
    """
    if not _TRAILING_FRAGMENT.search(prev):
        return prev, text
    match = _LEADING_FRAGMENT.match(text)
    if not match:
        return prev, text
    return prev[:-1] + match.group(1), text[match.end() :]


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or bool(_BOLD_FONT.search(span["font"]))


def _raw_line(spans: list[dict]) -> RawLine:
    text = "".join(s["text"] for s in spans)
    visible = [s for s in spans if s["text"].strip()] or spans
    chars = sum(len(s["text"].strip()) for s in visible) or 1
    bold_chars = sum(len(s["text"].strip()) for s in visible if _is_bold(s))
    main_span = max(visible, key=lambda s: len(s["text"].strip()))
    return RawLine(text=text, size=main_span["size"], bold=bold_chars / chars >= 0.8)


def _read_page(page: pymupdf.Page) -> list[RawBlock]:
    blocks = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:  # 0 = text; 1 = image
            continue
        lines = [_raw_line(line["spans"]) for line in block["lines"] if line["spans"]]
        if lines:
            blocks.append(lines)
    return blocks


def guess_title(meta_title: str, first_page: list[RawBlock], fallback: str) -> str:
    """PDF metadata title if usable, else the largest-font text on page 1."""
    meta_title = (meta_title or "").strip()
    if len(meta_title) > 5 and not meta_title.lower().startswith(("microsoft word", "untitled")):
        return meta_title
    lines = [ln for block in first_page for ln in block if not _is_noise(ln.text)]
    if not lines:
        return fallback
    largest = max(ln.size for ln in lines)
    title_lines: list[str] = []
    for ln in lines:  # first contiguous run of largest-size lines
        if abs(ln.size - largest) < 0.5:
            title_lines.append(ln.text)
        elif title_lines:
            break
    return clean_text(" ".join(title_lines)) or fallback


def load_pdf(path: str | Path) -> Paper:
    path = Path(path)
    with pymupdf.open(path) as doc:
        pages = [_read_page(page) for page in doc]
        meta_title = (doc.metadata or {}).get("title", "")
    return Paper(
        paper_id=slugify(path.stem),
        title=guess_title(meta_title, pages[0] if pages else [], fallback=path.stem),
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
