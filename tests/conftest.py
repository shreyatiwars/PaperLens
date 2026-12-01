from pathlib import Path

import pymupdf
import pytest


def write_pdf(path: Path, pages: list[list[str]], title: str = "") -> Path:
    """Write a simple PDF where each string is placed as its own, well-separated block."""
    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page()
        y = 72
        for text in blocks:
            rect = pymupdf.Rect(72, y, 540, y + 120)
            page.insert_textbox(rect, text, fontsize=10)
            y += 140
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
                "Abstract",
                "We study attention. Attention is useful.",
                "1 Introduction",
                "Recurrent models are slow. Attention lets every token see every other token.",
            ],
            [
                "2 Method",
                "Our model stacks self-attention layers with residual connections.",
                "3",  # a lone page number: should be dropped as noise
            ],
        ],
    )
