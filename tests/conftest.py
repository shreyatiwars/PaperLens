from pathlib import Path

import pymupdf
import pytest

# Text styles for generated PDFs: (font, size). "hebo" is built-in Helvetica-Bold.
STYLES = {
    "body": ("helv", 10),
    "h": ("hebo", 12),  # section heading
    "title": ("hebo", 16),
}


def write_pdf(path: Path, pages: list[list], title: str = "") -> Path:
    """Write a PDF where each item is placed as its own, well-separated block.

    An item is either a plain string (body text) or a (text, style) tuple with
    style in STYLES, e.g. ("1 Introduction", "h").
    """
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page()
        y = 72
        for item in items:
            text, style = (item, "body") if isinstance(item, str) else item
            font, size = STYLES[style]
            rect = pymupdf.Rect(72, y, 540, y + 100)
            page.insert_textbox(rect, text, fontname=font, fontsize=size)
            y += 110
    if title:
        doc.set_metadata({"title": title})
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def make_pdf():
    """Factory fixture: make_pdf(path, pages, title='') -> Path."""
    return write_pdf


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    return write_pdf(
        tmp_path / "Toy Transformer Paper.pdf",
        title="A Toy Paper About Transformers",
        pages=[
            [
                ("Abstract", "h"),
                "We study attention. Attention is useful.",
                ("1 Introduction", "h"),
                "Recurrent models are slow. Attention lets every token see every other token.",
                "1. Not a heading: a numbered list item in body text.",
            ],
            [
                ("2 Method", "h"),
                "Our model stacks self-attention layers with residual connections.",
                "3",  # a lone page number: should be dropped as noise
            ],
        ],
    )
