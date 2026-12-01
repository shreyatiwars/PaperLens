"""Retrieval: question -> the k most useful chunks, plus a "should we answer?" signal.

Pipeline (mode="hybrid", the default):
1. Dense: embed the query, take the top `candidates` chunks from Chroma.
2. Sparse: BM25 over the same chunks, top `candidates`.
3. Fuse with Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (rrf_k + rank).
   RRF uses ranks only, so we never compare BM25 scores (unbounded) with cosine
   similarities (-1..1). rrf_k=60 is the value from the original RRF paper; it damps
   the advantage of the very top ranks so one list cannot dominate.
4. Optional: rerank the fused candidates with a cross-encoder, which reads query and
   chunk *together* (more accurate than comparing two independent vectors, but one
   model call per candidate, so only affordable on a short list).
5. Relevance gate: `confident` is False when even the best dense match is weak. The
   generation step refuses to answer in that case instead of improvising.

The BM25 index lives in memory and is rebuilt from the store's documents when the
store's size changes -- cheap for thousands of chunks, and Chroma stays the single
source of truth.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from paperlens.bm25 import BM25Index
from paperlens.config import Settings
from paperlens.embeddings import Embedder
from paperlens.index import embedding_text, make_embedder, open_store
from paperlens.models import Chunk
from paperlens.store import ChunkStore

Mode = Literal["dense", "bm25", "hybrid"]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # final ranking score (meaning depends on mode / reranking)
    dense_score: float | None = None  # cosine similarity, if found by dense search
    bm25_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    hits: list[RetrievedChunk]
    best_dense_score: float  # top-1 cosine similarity for this query
    confident: bool  # best_dense_score >= threshold


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.name = model_name
        self._model = None

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.name)
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Fuse several ranked lists of ids into one score per id."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 20,
        min_relevance: float = 0.3,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.min_relevance = min_relevance
        self.rrf_k = rrf_k
        self._bm25: BM25Index | None = None
        self._bm25_chunks: list[Chunk] = []

    def _bm25_index(self) -> tuple[BM25Index, list[Chunk]]:
        if self._bm25 is None or len(self._bm25_chunks) != self.store.count():
            self._bm25_chunks = self.store.all_chunks()
            self._bm25 = BM25Index([embedding_text(c) for c in self._bm25_chunks])
        return self._bm25, self._bm25_chunks

    def _sparse(self, query: str, paper_id: str | None) -> list[RetrievedChunk]:
        index, chunks = self._bm25_index()
        allowed = None
        if paper_id:
            allowed = [i for i, c in enumerate(chunks) if c.paper_id == paper_id]
        return [
            RetrievedChunk(chunk=chunks[i], score=s, bm25_score=s)
            for i, s in index.top_k(query, self.candidates, allowed)
        ]

    def retrieve(
        self, query: str, k: int = 5, paper_id: str | None = None, mode: Mode = "hybrid"
    ) -> RetrievalResult:
        # Dense search always runs: it also provides the relevance signal.
        dense = [
            RetrievedChunk(chunk=h.chunk, score=h.score, dense_score=h.score)
            for h in self.store.search(
                self.embedder.embed_query(query), k=self.candidates, paper_id=paper_id
            )
        ]
        best_dense = dense[0].dense_score if dense else 0.0

        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            ranked = self._sparse(query, paper_id)
        else:
            ranked = self._fuse(dense, self._sparse(query, paper_id))

        if self.reranker and ranked:
            ranked = self._rerank(query, ranked)

        return RetrievalResult(
            query=query,
            hits=ranked[:k],
            best_dense_score=best_dense,
            confident=best_dense >= self.min_relevance,
        )

    def _fuse(
        self, dense: list[RetrievedChunk], sparse: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        fused = reciprocal_rank_fusion(
            [[h.chunk.chunk_id for h in dense], [h.chunk.chunk_id for h in sparse]], k=self.rrf_k
        )
        chunks = {h.chunk.chunk_id: h.chunk for h in [*dense, *sparse]}
        dense_scores = {h.chunk.chunk_id: h.dense_score for h in dense}
        bm25_scores = {h.chunk.chunk_id: h.bm25_score for h in sparse}
        merged = [
            RetrievedChunk(
                chunk=chunks[cid],
                score=score,
                dense_score=dense_scores.get(cid),
                bm25_score=bm25_scores.get(cid),
            )
            for cid, score in fused.items()
        ]
        return sorted(merged, key=lambda h: h.score, reverse=True)

    def _rerank(self, query: str, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        pool = hits[: self.candidates]
        scores = self.reranker.score(query, [embedding_text(h.chunk) for h in pool])
        reranked = [replace(h, score=s, rerank_score=s) for h, s in zip(pool, scores, strict=True)]
        return sorted(reranked, key=lambda h: h.score, reverse=True)


def build_retriever(settings: Settings) -> Retriever:
    embedder = make_embedder(settings)
    return Retriever(
        store=open_store(settings, embedder),
        embedder=embedder,
        reranker=CrossEncoderReranker(settings.reranker_model) if settings.rerank else None,
        candidates=settings.retrieval_candidates,
        min_relevance=settings.min_relevance,
    )
