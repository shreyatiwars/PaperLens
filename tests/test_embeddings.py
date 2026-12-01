import math

import pytest

from paperlens.embeddings import HashingEmbedder, SentenceTransformerEmbedder


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hashing_embedder_is_normalized_and_deterministic():
    emb = HashingEmbedder(dim=64)
    a, b = emb.embed_documents(["LLM peer review", "LLM peer review"])
    assert a == b
    assert math.isclose(dot(a, a), 1.0)
    assert len(a) == 64


def test_hashing_embedder_ranks_word_overlap_higher():
    emb = HashingEmbedder()
    q = emb.embed_query("reviewer feedback quality")
    close, far = emb.embed_documents(["quality of reviewer feedback", "graph neural networks"])
    assert dot(q, close) > dot(q, far)


def test_hashing_embedder_empty_text():
    assert HashingEmbedder(dim=8).embed_query("") == [0.0] * 8


@pytest.mark.slow
def test_sentence_transformer_captures_meaning():
    """Downloads all-MiniLM-L6-v2 (~90 MB) on first run. Run with: pytest -m slow"""
    emb = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    q = emb.embed_query("Can language models write useful critiques of scientific papers?")
    close, far = emb.embed_documents(
        [
            "We evaluate GPT-4 as a generator of peer-review feedback for manuscripts.",
            "The recipe needs two cups of flour and an egg.",
        ]
    )
    assert len(q) == 384
    assert math.isclose(dot(q, q), 1.0, rel_tol=1e-4)
    assert dot(q, close) > dot(q, far) + 0.2  # semantic match without shared keywords
    assert emb.max_tokens == 256
