import pytest

from paperlens.chunking import _split_long, chunk_paper, split_units
from paperlens.models import Paper, TextBlock


def make_paper(blocks: list[tuple[str, int, str]]) -> Paper:
    return Paper(
        paper_id="toy",
        title="Toy",
        source_path="toy.pdf",
        num_pages=max(p for _, p, _ in blocks),
        blocks=[TextBlock(section=s, page=p, text=t) for s, p, t in blocks],
    )


def sentences(n: int, prefix: str = "Fact") -> str:
    return " ".join(f"{prefix} number {i} is stated here." for i in range(n))


def test_split_units_on_sentences():
    units = split_units("First one. Second one! Third? et al. 2020 shows it.", page=3, max_len=100)
    assert [u.text for u in units] == [
        "First one.",
        "Second one!",
        "Third? et al.",  # no split before a lowercase word
        "2020 shows it.",  # over-split after "al." -- harmless, units get re-packed
    ]
    assert {u.page for u in units} == {3}


def test_split_long_respects_max_len():
    text = "word " * 50 + "x" * 75
    pieces = _split_long(text.strip(), max_len=30)
    assert all(len(p) <= 30 for p in pieces)
    assert "".join(pieces).replace(" ", "") == text.replace(" ", "")


def test_chunks_respect_size_and_overlap():
    paper = make_paper([("Intro", 1, sentences(40))])
    chunks = chunk_paper(paper, chunk_size=200, chunk_overlap=60)

    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        # the next chunk begins with a sentence that ended the previous one
        first_sentence = nxt.text.split(". ")[0]
        assert first_sentence in prev.text


def test_no_text_is_lost():
    text = sentences(30)
    chunks = chunk_paper(make_paper([("Intro", 1, text)]), chunk_size=150, chunk_overlap=40)
    covered = " ".join(c.text for c in chunks)
    for i in range(30):
        assert f"Fact number {i} is stated here." in covered


def test_chunks_never_cross_sections():
    paper = make_paper(
        [
            ("Abstract", 1, sentences(3, "Abs")),
            ("1 Introduction", 1, sentences(10, "Intro")),
            ("2 Method", 2, sentences(10, "Meth")),
        ]
    )
    for c in chunk_paper(paper, chunk_size=150, chunk_overlap=40):
        if c.section == "2 Method":
            assert "Intro" not in c.text
        if c.section == "1 Introduction":
            assert "Meth" not in c.text and "Abs" not in c.text


def test_page_range_spans_page_break():
    paper = make_paper([("Intro", 1, "Ends on page one."), ("Intro", 2, "Starts page two.")])
    (chunk,) = chunk_paper(paper, chunk_size=500, chunk_overlap=50)
    assert (chunk.page_start, chunk.page_end) == (1, 2)


def test_references_excluded_by_default():
    paper = make_paper([("Intro", 1, "Real content."), ("References", 9, "[1] Vaswani et al.")])
    assert [c.section for c in chunk_paper(paper)] == ["Intro"]
    assert len(chunk_paper(paper, exclude_sections=frozenset())) == 2


def test_ids_are_deterministic_and_ordered():
    paper = make_paper([("Intro", 1, sentences(20))])
    a = chunk_paper(paper, chunk_size=150, chunk_overlap=30)
    b = chunk_paper(paper, chunk_size=150, chunk_overlap=30)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert [c.chunk_index for c in a] == list(range(len(a)))
    assert a[0].chunk_id == "toy::c0000"


def test_oversized_sentence_is_split():
    paper = make_paper([("Intro", 1, "x " * 500)])
    chunks = chunk_paper(paper, chunk_size=100, chunk_overlap=20)
    assert all(len(c.text) <= 100 for c in chunks)


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_paper(make_paper([("Intro", 1, "Hi.")]), chunk_size=100, chunk_overlap=100)
