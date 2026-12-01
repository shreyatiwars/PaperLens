"""Embedders: text -> unit-length vectors.

Everything downstream depends only on the small `Embedder` protocol, so the model is
swappable (and tests don't need to download one).

- `SentenceTransformerEmbedder`: the real thing (default all-MiniLM-L6-v2: 384 dims,
  fast on CPU, max input 256 word-pieces -- longer text is silently truncated).
- `HashingEmbedder`: a deterministic bag-of-words baseline with no model download.
  Used in unit tests, and useful in evaluation as a "lexical-ish" lower bound that the
  semantic model should beat.

Vectors are L2-normalized, so cosine similarity == dot product.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

Vector = list[float]


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        device: str | None = None,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        # Some models (e5, bge) are trained with "query: " / "passage: " prefixes;
        # MiniLM is not, so both default to empty.
        self.name = model_name
        self.batch_size = batch_size
        self.device = device
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._model = None

    @property
    def model(self):
        if self._model is None:  # lazy: importing torch + loading weights takes seconds
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device=self.device)
        return self._model

    @property
    def max_tokens(self) -> int:
        return self.model.max_seq_length

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer(self.document_prefix + text)["input_ids"])

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        vectors = self.model.encode(
            [self.document_prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 256,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> Vector:
        return self.model.encode(self.query_prefix + text, normalize_embeddings=True).tolist()


_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Bag-of-words hashed into `dim` buckets ("hashing trick"), L2-normalized."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _embed(self, text: str) -> Vector:
        vec = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            # md5, not hash(): Python's str hash is randomized per process
            bucket = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "little")
            vec[bucket % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)
