"""Chunking: Paper -> list[Chunk].

Strategy ("sentence-packing within sections"):
1. Split each block into sentence-sized *units*, each remembering its page.
   Units longer than `chunk_size` are split on word boundaries (hard-cut as last resort).
2. Within one section, greedily pack units into a chunk until the next unit would
   exceed `chunk_size` characters.
3. Start the next chunk with the trailing units of the previous one, up to
   `chunk_overlap` characters, so a fact straddling a boundary is still retrievable.
4. Never let a chunk cross a section boundary: every chunk has exactly one
   section, which keeps citations precise and makes `get_section` trivial.

Sizes are in characters, not tokens. all-MiniLM-L6-v2 truncates input at 256
word-pieces, and ~800 characters of English is roughly 180-200 of them, so the
default leaves headroom. Characters are cheap to compute and model-independent;
the cost is that the true token count varies with vocabulary (math, code, names).
"""

import re
from dataclasses import dataclass
from itertools import groupby

from paperlens.models import Chunk, Paper

DEFAULT_EXCLUDED_SECTIONS = frozenset({"references", "bibliography"})

# Split after . ! ? when followed by whitespace and something sentence-initial.
# Over-splitting ("et al. 2020", "Fig. 3") is harmless: units are re-packed anyway.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


@dataclass(frozen=True)
class _Unit:
    text: str
    page: int


def _split_long(text: str, max_len: int) -> list[str]:
    """Split `text` on spaces into pieces of at most `max_len` chars."""
    pieces: list[str] = []
    current = ""
    for word in text.split(" "):
        while len(word) > max_len:  # a single absurdly long token (URL, formula)
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:max_len])
            word = word[max_len:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_len:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def split_units(text: str, page: int, max_len: int) -> list[_Unit]:
    units = []
    for sentence in _SENTENCE_BOUNDARY.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        for piece in _split_long(sentence, max_len) if len(sentence) > max_len else [sentence]:
            units.append(_Unit(piece, page))
    return units


def _joined_len(units: list[_Unit]) -> int:
    return sum(len(u.text) for u in units) + max(len(units) - 1, 0)


def _overlap_tail(units: list[_Unit], overlap: int) -> list[_Unit]:
    """Longest suffix of `units` whose joined length fits in `overlap` chars."""
    tail: list[_Unit] = []
    for unit in reversed(units):
        if _joined_len([unit, *tail]) > overlap:
            break
        tail.insert(0, unit)
    return tail


def _pack(units: list[_Unit], chunk_size: int, overlap: int) -> list[list[_Unit]]:
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    has_new = False  # does `current` contain anything not already emitted?
    for unit in units:
        if current and _joined_len([*current, unit]) > chunk_size:
            if has_new:
                groups.append(current)
                current = _overlap_tail(current, overlap)
            # Drop overlap from the front until the new unit fits.
            while current and _joined_len([*current, unit]) > chunk_size:
                current.pop(0)
            has_new = False
        current.append(unit)
        has_new = True
    if current and has_new:
        groups.append(current)
    return groups


def chunk_paper(
    paper: Paper,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    exclude_sections: frozenset[str] = DEFAULT_EXCLUDED_SECTIONS,
) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for section, blocks in groupby(paper.blocks, key=lambda b: b.section):
        if section.lower() in exclude_sections:
            continue
        units = [u for b in blocks for u in split_units(b.text, b.page, chunk_size)]
        for group in _pack(units, chunk_size, chunk_overlap):
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{paper.paper_id}::c{index:04d}",
                    paper_id=paper.paper_id,
                    paper_title=paper.title,
                    section=section,
                    page_start=min(u.page for u in group),
                    page_end=max(u.page for u in group),
                    chunk_index=index,
                    text=" ".join(u.text for u in group),
                )
            )
    return chunks
