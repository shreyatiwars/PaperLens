import pytest

from paperlens.embeddings import HashingEmbedder
from paperlens.models import Chunk
from paperlens.retrieval import Retriever, reciprocal_rank_fusion
from paperlens.store import ChunkStore

EMB = HashingEmbedder(dim=256)

TEXTS = {
    ("marg", 0): "Multi-agent review generation splits a long paper across worker agents.",
    ("marg", 1): "In the user study MARG-S produced 3.7 good comments per paper.",
    ("marg", 2): "Agents exchange messages with a leader agent to write the review.",
    ("rgpt", 0): "GPT-4 detected deliberately inserted errors in 7 of 13 short papers.",
    ("rgpt", 1): "Checklist verification accuracy was 86.6 percent for GPT-4.",
}


def make_chunk(paper_id: str, i: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{paper_id}::c{i:04d}",
        paper_id=paper_id,
        paper_title=paper_id.upper(),
        section="Results",
        page_start=1,
        page_end=1,
        chunk_index=i,
        text=text,
    )


@pytest.fixture
def store(tmp_path):
    s = ChunkStore(tmp_path / "chroma", name="test-retrieval")
    chunks = [make_chunk(p, i, t) for (p, i), t in TEXTS.items()]
    s.add(chunks, EMB.embed_documents([c.text for c in chunks]), source_hash="h")
    return s


class ReverseReranker:
    """Fake cross-encoder: prefers shorter texts, so its effect is easy to see."""

    def score(self, query, texts):
        return [-float(len(t)) for t in texts]


def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused["a"] == fused["b"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == fused["d"] == pytest.approx(1 / 63)  # same rank, one list each
    assert fused["a"] > fused["c"]
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_item_in_both_lists_beats_top_of_one():
    fused = reciprocal_rank_fusion([["x", "both"], ["y", "both"]])
    assert fused["both"] > fused["x"]


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_modes_find_exact_number(store, mode):
    result = Retriever(store, EMB).retrieve("3.7 good comments", k=2, mode=mode)
    assert result.hits[0].chunk.chunk_id == "marg::c0001"


def test_hybrid_hits_carry_both_scores(store):
    hits = Retriever(store, EMB).retrieve("GPT-4 checklist accuracy", k=3).hits
    top = hits[0]
    assert top.chunk.chunk_id == "rgpt::c0001"
    assert top.dense_score is not None and top.bm25_score is not None


def test_paper_filter_applies_to_both_retrievers(store):
    result = Retriever(store, EMB).retrieve("GPT-4 errors agents", k=5, paper_id="marg")
    assert {h.chunk.paper_id for h in result.hits} == {"marg"}


def test_relevance_gate(store):
    retriever = Retriever(store, EMB, min_relevance=0.3)
    assert retriever.retrieve("MARG-S good comments user study").confident
    off_topic = retriever.retrieve("best sourdough bread recipe")
    assert not off_topic.confident and off_topic.best_dense_score < 0.3


def test_reranker_reorders_and_records_scores(store):
    result = Retriever(store, EMB, reranker=ReverseReranker()).retrieve("agents review", k=5)
    lengths = [len(h.chunk.text) for h in result.hits]
    assert lengths == sorted(lengths)
    assert all(h.rerank_score is not None for h in result.hits)


def test_bm25_index_refreshes_when_store_grows(store):
    retriever = Retriever(store, EMB)
    assert retriever.retrieve("zebrafish", mode="bm25").hits == []
    new = make_chunk("bio", 0, "Zebrafish embryos were imaged daily.")
    store.add([new], EMB.embed_documents([new.text]), source_hash="h2")
    assert retriever.retrieve("zebrafish", mode="bm25").hits[0].chunk.paper_id == "bio"


def test_empty_store(tmp_path):
    result = Retriever(ChunkStore(tmp_path / "c", name="empty"), EMB).retrieve("anything")
    assert result.hits == [] and not result.confident


@pytest.mark.slow
def test_cross_encoder_prefers_answering_passage():
    """Downloads cross-encoder/ms-marco-MiniLM-L-6-v2 (~90 MB). Run with: pytest -m slow"""
    from paperlens.retrieval import CrossEncoderReranker

    answer, distractor = CrossEncoderReranker().score(
        "How many good comments per paper did MARG-S generate?",
        [
            "In a user study, MARG-S generated 3.7 good comments per paper.",
            "MARG-S uses expert agents for experiments, clarity and impact.",
        ],
    )
    assert answer > distractor
