"""Core domain models shared by ingestion, indexing, retrieval and generation.

These are Pydantic models (not plain dataclasses) because they cross boundaries:
they become Chroma metadata, agent tool results and API responses.
"""

from typing import Literal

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


class Citation(BaseModel):
    """A source the answer relies on, resolved from a marker like [S2] to a real chunk."""

    marker: str = Field(description="Marker used in the answer text, e.g. 'S2'")
    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page_start: int
    page_end: int
    snippet: str = Field(description="Start of the chunk text, for display")


RefusalReason = Literal["low_relevance", "not_in_sources", "generation_failed"]


class ToolStep(BaseModel):
    """One tool call made by the agent, kept for transparency and debugging."""

    tool: str
    arguments: dict
    result_summary: str


class Answer(BaseModel):
    """The structured response for one question."""

    question: str
    answerable: bool
    answer: str = Field(description="Answer text with inline markers like [S1][S3]")
    citations: list[Citation] = Field(default_factory=list)
    refusal_reason: RefusalReason | None = None
    retrieval_score: float = Field(description="Top-1 cosine similarity of the retrieval")
    model: str
    trace: list[ToolStep] = Field(default_factory=list, description="Agent tool calls, if any")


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
