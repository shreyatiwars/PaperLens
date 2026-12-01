"""Indexing pipeline: folder of PDFs -> chunks -> embeddings -> ChunkStore.

Incremental: each chunk carries a hash of its source file, so unchanged papers are
skipped, changed papers are re-indexed (old chunks deleted first, since the new
version may produce fewer chunks), and papers removed from the folder are dropped.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from paperlens.chunking import chunk_paper
from paperlens.config import Settings
from paperlens.embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from paperlens.ingest import load_pdf, slugify
from paperlens.models import Chunk
from paperlens.store import ChunkStore, collection_name

log = logging.getLogger(__name__)


@dataclass
class IndexReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    new_chunks: int = 0
    truncated_chunks: int = 0  # chunks longer than the embedding model's input limit


def embedding_text(chunk: Chunk) -> str:
    """Text that gets embedded: chunk prefixed with its paper title and section.

    A chunk like "We find that it outperforms all baselines" says nothing about
    *what* is being evaluated; the header supplies that context. The stored and
    displayed text stays the raw chunk.
    """
    return f"{chunk.paper_title} | {chunk.section}\n{chunk.text}"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_index(
    papers_dir: str | Path,
    store: ChunkStore,
    embedder: Embedder,
    chunk_size: int,
    chunk_overlap: int,
    rebuild: bool = False,
) -> IndexReport:
    report = IndexReport()
    paths = {slugify(p.stem): p for p in sorted(Path(papers_dir).glob("*.pdf"))}
    if len(paths) != len(list(Path(papers_dir).glob("*.pdf"))):
        raise ValueError("Two PDF filenames map to the same paper id; rename one.")

    for paper_id in {p["paper_id"] for p in store.list_papers()} - paths.keys():
        store.delete_paper(paper_id)
        report.removed.append(paper_id)

    for paper_id, path in paths.items():
        digest = file_hash(path)
        if not rebuild and store.paper_hash(paper_id) == digest:
            report.skipped.append(paper_id)
            continue

        chunks = chunk_paper(load_pdf(path), chunk_size, chunk_overlap)
        texts = [embedding_text(c) for c in chunks]
        report.truncated_chunks += _count_truncated(embedder, texts)

        store.delete_paper(paper_id)
        store.add(chunks, embedder.embed_documents(texts), source_hash=digest)
        report.indexed.append(paper_id)
        report.new_chunks += len(chunks)
        log.info("indexed %s: %d chunks", paper_id, len(chunks))
    return report


def _count_truncated(embedder: Embedder, texts: list[str]) -> int:
    if not isinstance(embedder, SentenceTransformerEmbedder):
        return 0
    limit = embedder.max_tokens
    return sum(embedder.count_tokens(t) > limit for t in texts)


def make_embedder(settings: Settings) -> Embedder:
    """'hashing-<dim>' selects the offline baseline; anything else is a HF model id."""
    if settings.embedding_model.startswith("hashing-"):
        return HashingEmbedder(dim=int(settings.embedding_model.removeprefix("hashing-")))
    return SentenceTransformerEmbedder(
        settings.embedding_model, batch_size=settings.embedding_batch_size
    )


def open_store(settings: Settings, embedder: Embedder) -> ChunkStore:
    name = collection_name(embedder.name, settings.chunk_size, settings.chunk_overlap)
    return ChunkStore(settings.chroma_dir, name=name)
