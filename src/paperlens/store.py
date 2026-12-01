"""Vector store: a thin wrapper around one Chroma collection of chunks.

Design notes:
- We pass pre-computed embeddings; Chroma never embeds anything itself. That keeps
  the embedding model explicit and lets us swap it without touching storage code.
- One collection per (embedding model, chunk size, overlap). Vectors from different
  models live in different spaces; mixing them in one index would be a silent bug.
  Separate collections also let evaluation compare chunk sizes side by side.
- Cosine distance (HNSW index). Chroma returns distance; we expose similarity = 1 - d.
"""

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from paperlens.embeddings import Vector
from paperlens.ingest import slugify
from paperlens.models import Chunk

_BATCH = 1000  # Chroma caps the number of records per call


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # cosine similarity, higher is better


def collection_name(embedder_name: str, chunk_size: int, chunk_overlap: int) -> str:
    # Chroma names: 3-512 chars of [a-zA-Z0-9._-], starting and ending alphanumeric.
    return f"chunks-{slugify(embedder_name)}-cs{chunk_size}-ov{chunk_overlap}"


def _to_metadata(chunk: Chunk, source_hash: str) -> dict:
    return {
        "paper_id": chunk.paper_id,
        "paper_title": chunk.paper_title,
        "section": chunk.section,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "chunk_index": chunk.chunk_index,
        "source_hash": source_hash,
    }


def _to_chunk(chunk_id: str, text: str, meta: dict) -> Chunk:
    fields = {k: v for k, v in meta.items() if k != "source_hash"}
    return Chunk(chunk_id=chunk_id, text=text, **fields)


class ChunkStore:
    def __init__(self, path: str | Path, name: str) -> None:
        client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.name = name
        self._col = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self._col.count()

    def add(self, chunks: list[Chunk], embeddings: list[Vector], source_hash: str) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for i in range(0, len(chunks), _BATCH):
            batch = chunks[i : i + _BATCH]
            self._col.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=embeddings[i : i + _BATCH],
                metadatas=[_to_metadata(c, source_hash) for c in batch],
            )

    def search(self, query: Vector, k: int = 5, paper_id: str | None = None) -> list[SearchHit]:
        if self.count() == 0:
            return []
        result = self._col.query(
            query_embeddings=[query],
            n_results=min(k, self.count()),
            where={"paper_id": paper_id} if paper_id else None,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchHit(chunk=_to_chunk(cid, doc, meta), score=1.0 - dist)
            for cid, doc, meta, dist in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]

    def get_paper_chunks(self, paper_id: str) -> list[Chunk]:
        """All chunks of one paper, in reading order."""
        result = self._col.get(where={"paper_id": paper_id}, include=["documents", "metadatas"])
        chunks = [
            _to_chunk(cid, doc, meta)
            for cid, doc, meta in zip(
                result["ids"], result["documents"], result["metadatas"], strict=True
            )
        ]
        return sorted(chunks, key=lambda c: c.chunk_index)

    def all_chunks(self) -> list[Chunk]:
        """Every chunk in the collection (used to build the in-memory BM25 index)."""
        result = self._col.get(include=["documents", "metadatas"])
        return [
            _to_chunk(cid, doc, meta)
            for cid, doc, meta in zip(
                result["ids"], result["documents"], result["metadatas"], strict=True
            )
        ]

    def paper_hash(self, paper_id: str) -> str | None:
        """Hash of the file the paper was indexed from, or None if not indexed."""
        result = self._col.get(where={"paper_id": paper_id}, limit=1, include=["metadatas"])
        return result["metadatas"][0]["source_hash"] if result["ids"] else None

    def delete_paper(self, paper_id: str) -> None:
        self._col.delete(where={"paper_id": paper_id})

    def list_papers(self) -> list[dict]:
        """One entry per indexed paper: id, title, number of chunks.

        Reads all metadata: fine for hundreds of papers; a real catalog table would
        replace this at larger scale.
        """
        papers: dict[str, dict] = {}
        for meta in self._col.get(include=["metadatas"])["metadatas"]:
            entry = papers.setdefault(
                meta["paper_id"],
                {"paper_id": meta["paper_id"], "title": meta["paper_title"], "num_chunks": 0},
            )
            entry["num_chunks"] += 1
        return sorted(papers.values(), key=lambda p: p["paper_id"])
