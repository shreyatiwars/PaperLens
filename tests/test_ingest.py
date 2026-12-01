import pytest

from paperlens.ingest import (
    PREAMBLE,
    RawLine,
    clean_text,
    detect_heading,
    extract_blocks,
    guess_title,
    load_papers,
    load_pdf,
    match_heading,
    slugify,
)

BODY = 10.0


def body(*lines: str) -> list[RawLine]:
    return [RawLine(t, size=BODY) for t in lines]


def bold(*lines: str, size: float = 12.0) -> list[RawLine]:
    return [RawLine(t, size=size, bold=True) for t in lines]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("trans-\nformer models", "transformer models"),
        ("ﬁne-tuning", "fine-tuning"),  # ligature
        ("lots   of\n\nspace ", "lots of space"),
        ("state-of-the-art", "state-of-the-art"),  # real hyphens survive
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Abstract", "Abstract"),
        ("INTRODUCTION", "Introduction"),
        ("Related Work:", "Related Work"),
        ("3 Model Architecture", "3 Model Architecture"),
        ("3.2.1 Scaled Dot-Product Attention", "3.2.1 Scaled Dot-Product Attention"),
        ("IV. RESULTS", "IV. RESULTS"),
        ("A.2 Pruning out participants", "A.2 Pruning out participants"),
        ("Appendix B: Prompts", "Appendix B: Prompts"),
    ],
)
def test_detect_heading_positive(line, expected):
    assert detect_heading(line) == expected


@pytest.mark.parametrize(
    "line",
    [
        "We introduce a new model.",  # sentence
        "3 2.5 4.1 7.0",  # table row
        "2019 Conference on Neural Information Processing",  # 4-digit number
        "1 This heading is far too long to be a real section heading in any paper",
        "1. Identifying errors:",  # list item lead-in
        "",
    ],
)
def test_detect_heading_negative(line):
    assert detect_heading(line) is None


def test_match_heading_joins_number_split_from_title():
    # PyMuPDF often emits "1" and "Introduction" as separate lines of one block
    assert match_heading(bold("1", "Introduction") + body("Text."), BODY) == ("1 Introduction", 2)


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (bold("2 Method"), "2 Method"),
        (bold("Abstract", size=9.0), "Abstract"),  # slightly smaller but bold: ok
        ([RawLine("3 Results", size=14.0)], "3 Results"),  # not bold but clearly larger
        (body("3 Results"), None),  # right text, body font: list item / table row
        (bold("Abstract", size=4.2), None),  # tiny bold text inside a figure
    ],
)
def test_match_heading_uses_font(lines, expected):
    assert match_heading(lines, BODY)[0] == expected


def test_slugify():
    assert slugify("Attention Is All You Need") == "attention-is-all-you-need"
    assert slugify("!!!") == "paper"


def test_extract_blocks_tracks_sections_and_pages():
    pages = [
        [body("Some Title"), bold("Abstract"), body("We do things."), bold("1") + bold("Intro")],
        [
            body("arXiv:1706.03762v7 [cs.CL]"),
            body("More intro."),
            body("12"),
            bold("2 Method") + body("Method", "text."),  # heading sharing a block
            body("1. A list item"),
        ],
    ]
    got = [(b.section, b.page, b.text) for b in extract_blocks(pages, body_size=BODY)]
    assert got == [
        (PREAMBLE, 1, "Some Title"),
        ("Abstract", 1, "We do things."),
        ("1 Intro", 2, "More intro."),  # section carries across pages
        ("2 Method", 2, "Method text."),
        ("2 Method", 2, "1. A list item"),
    ]


def test_word_hyphenated_across_blocks_is_rejoined():
    pages = [[body("the vast ma-")], [body("jority of comments."), body("Self-attention is used.")]]
    got = [(b.page, b.text) for b in extract_blocks(pages, body_size=BODY)]
    assert got == [(1, "the vast majority"), (2, "of comments."), (2, "Self-attention is used.")]


def test_guess_title_prefers_metadata_then_largest_font():
    page = [bold("A Long Paper Title", size=16) + bold("Over Two Lines", size=16), body("Authors")]
    assert guess_title("Real Title From Metadata", page, "fb") == "Real Title From Metadata"
    assert guess_title("", page, "fb") == "A Long Paper Title Over Two Lines"
    assert guess_title("Microsoft Word - draft.docx", [], "fb") == "fb"


def test_load_pdf_end_to_end(sample_pdf):
    paper = load_pdf(sample_pdf)
    assert paper.paper_id == "toy-transformer-paper"
    assert paper.title == "A Toy Paper About Transformers"
    assert paper.num_pages == 2
    assert paper.sections == ["Abstract", "1 Introduction", "2 Method"]

    method = [b for b in paper.blocks if b.section == "2 Method"]
    assert len(method) == 1 and method[0].page == 2
    assert "residual connections" in method[0].text
    assert all(b.text != "3" for b in paper.blocks)  # page number dropped


def test_title_falls_back_to_largest_text(tmp_path, make_pdf):
    path = make_pdf(tmp_path / "x.pdf", pages=[[("Fallback Title", "title"), "Body."]])
    assert load_pdf(path).title == "Fallback Title"


def test_load_papers_sorted_and_rejects_duplicate_ids(tmp_path, make_pdf):
    make_pdf(tmp_path / "b.pdf", pages=[["B."]])
    make_pdf(tmp_path / "a.pdf", pages=[["A."]])
    assert [p.paper_id for p in load_papers(tmp_path)] == ["a", "b"]

    make_pdf(tmp_path / "A!.pdf", pages=[["A again."]])  # slug "a" clashes
    with pytest.raises(ValueError, match="Duplicate"):
        load_papers(tmp_path)
