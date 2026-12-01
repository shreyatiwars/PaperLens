"""Central configuration.

Every tunable lives here so the rest of the code never reads environment
variables directly. Values come from (highest priority first): explicit
constructor arguments, environment variables prefixed with ``PAPERLENS_``,
a local ``.env`` file, and finally the defaults below.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PAPERLENS_",
        env_file=".env",
        extra="ignore",
    )

    # Paths
    papers_dir: Path = Path("data/papers")
    chroma_dir: Path = Path("data/chroma")

    # Chunking (measured in characters for now; revisited in the chunking step)
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # Embeddings + retrieval
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, gt=0)
    top_k: int = Field(default=5, gt=0)
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    retrieval_candidates: int = Field(default=20, gt=0)  # per list, before fusion/rerank
    # On by default: in the evaluation it raised hit@1 from 42% to 74% (MRR 0.58 -> 0.79)
    # for roughly a second of CPU time per question.
    rerank: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Below this top-1 cosine similarity the question is treated as out of scope.
    # Calibrated on the 3 sample papers with all-MiniLM-L6-v2: in-scope questions
    # scored 0.55-0.72, off-topic 0.08-0.21, on-topic-but-unanswerable 0.23-0.51.
    # Model-specific: re-calibrate when changing the embedding model.
    min_relevance: float = Field(default=0.4, ge=-1.0, le=1.0)

    # Generation
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "llama3.1:8b"
    agent_max_steps: int = Field(default=5, gt=0)  # tool-calling rounds per question

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings instance (cached; FastAPI can inject it as a dependency)."""
    return Settings()
