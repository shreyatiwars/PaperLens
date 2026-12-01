"""Core domain models shared by ingestion, indexing, retrieval and generation.

These are Pydantic models (not plain dataclasses) because they cross boundaries:
they become Chroma metadata, agent tool results and API responses.
"""

from pydantic import BaseModel, Field


class TextBlock(BaseModel):
    """A paragraph-sized piece of text plus where it was found."""

    text: str
    page: int = Field(ge=1, description="1-based page number")
    section: str


class Paper(BaseModel):
    """One ingested PDF, as an ordered list of text blocks."""

    paper_id: str
    title: str
    source_path: str
    num_pages: int
    blocks: list[TextBlock]

    @property
    def sections(self) -> list[str]:
        """Section names in reading order, without duplicates."""
        return list(dict.fromkeys(b.section for b in self.blocks))


class Chunk(BaseModel):
    """The unit we embed, retrieve and cite."""

    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page_start: int
    page_end: int
    chunk_index: int
    text: str
