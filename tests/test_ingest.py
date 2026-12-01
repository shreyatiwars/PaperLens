import pytest

from paperlens.ingest import (
    PREAMBLE,
    clean_text,
    detect_heading,
    extract_blocks,
    load_papers,
    load_pdf,
    slugify,
)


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
        "",
    ],
)
def test_detect_heading_negative(line):
    assert detect_heading(line) is None


def test_slugify():
    assert slugify("Attention Is All You Need") == "attention-is-all-you-need"
    assert slugify("!!!") == "paper"


def test_extract_blocks_tracks_sections_and_pages():
    pages = [
        ["Some Title", "Abstract", "We do things.", "1 Introduction\nIntro text here."],
        ["arXiv:1706.03762v7 [cs.CL]", "More intro.", "12", "2 Method", "Method text."],
    ]
    blocks = extract_blocks(pages)
    got = [(b.section, b.page, b.text) for b in blocks]
    assert got == [
        (PREAMBLE, 1, "Some Title"),
        ("Abstract", 1, "We do things."),
        ("1 Introduction", 1, "Intro text here."),  # heading sharing a block
        ("1 Introduction", 2, "More intro."),  # section carries across pages
        ("2 Method", 2, "Method text."),
    ]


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


def test_title_falls_back_to_first_line(tmp_path, make_pdf):
    path = make_pdf(tmp_path / "x.pdf", pages=[["Fallback Title", "Abstract", "Body."]])
    assert load_pdf(path).title == "Fallback Title"


def test_load_papers_sorted_and_rejects_duplicate_ids(tmp_path, make_pdf):
    make_pdf(tmp_path / "b.pdf", pages=[["Abstract", "B."]])
    make_pdf(tmp_path / "a.pdf", pages=[["Abstract", "A."]])
    assert [p.paper_id for p in load_papers(tmp_path)] == ["a", "b"]

    make_pdf(tmp_path / "A!.pdf", pages=[["Abstract", "A again."]])  # slug "a" clashes
    with pytest.raises(ValueError, match="Duplicate"):
        load_papers(tmp_path)
