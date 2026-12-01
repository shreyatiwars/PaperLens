import pytest

from paperlens.embeddings import HashingEmbedder
from paperlens.models import Chunk
from paperlens.store import ChunkStore, collection_name

EMB = HashingEmbedder(dim=128)


def chunk(paper_id: str, index: int, text: str, section: str = "Intro") -> Chunk:
    return Chunk(
        chunk_id=f"{paper_id}::c{index:04d}",
        paper_id=paper_id,
        paper_title=paper_id.title(),
        section=section,
        page_start=1,
        page_end=2,
        chunk_index=index,
        text=text,
    )


@pytest.fixture
def store(tmp_path):
    s = ChunkStore(tmp_path / "chroma", name="test-chunks")
    marg = [
        chunk("marg", 1, "agents communicate to generate review comments"),
        chunk("marg", 0, "multi agent review generation with GPT-4"),
    ]
    rgpt = [chunk("reviewergpt", 0, "LLMs detect errors in computer science papers")]
    s.add(marg, EMB.embed_documents([c.text for c in marg]), source_hash="h-marg")
    s.add(rgpt, EMB.embed_documents([c.text for c in rgpt]), source_hash="h-rgpt")
    return s


def test_search_returns_closest_chunk_with_metadata(store):
    hits = store.search(EMB.embed_query("detect errors in papers"), k=2)
    assert hits[0].chunk.chunk_id == "reviewergpt::c0000"
    assert hits[0].chunk.page_end == 2 and hits[0].chunk.section == "Intro"
    assert hits[0].score > hits[1].score


def test_search_can_filter_by_paper(store):
    hits = store.search(EMB.embed_query("detect errors"), k=5, paper_id="marg")
    assert {h.chunk.paper_id for h in hits} == {"marg"}


def test_search_k_larger_than_collection(store):
    assert len(store.search(EMB.embed_query("anything"), k=50)) == 3


def test_get_paper_chunks_in_reading_order(store):
    assert [c.chunk_index for c in store.get_paper_chunks("marg")] == [0, 1]


def test_paper_hash_and_delete(store):
    assert store.paper_hash("marg") == "h-marg"
    store.delete_paper("marg")
    assert store.paper_hash("marg") is None
    assert store.count() == 1


def test_upsert_is_idempotent(store):
    c = chunk("reviewergpt", 0, "LLMs detect errors in computer science papers")
    store.add([c], EMB.embed_documents([c.text]), source_hash="h-rgpt")
    assert store.count() == 3


def test_list_papers(store):
    assert store.list_papers() == [
        {"paper_id": "marg", "title": "Marg", "num_chunks": 2},
        {"paper_id": "reviewergpt", "title": "Reviewergpt", "num_chunks": 1},
    ]


def test_persists_across_instances(store, tmp_path):
    reopened = ChunkStore(tmp_path / "chroma", name="test-chunks")
    assert reopened.count() == 3


def test_empty_store_search(tmp_path):
    assert ChunkStore(tmp_path / "c", name="empty").search([0.1] * 128) == []


def test_collection_name_is_chroma_safe():
    name = collection_name("sentence-transformers/all-MiniLM-L6-v2", 800, 150)
    assert name == "chunks-sentence-transformers-all-minilm-l6-v2-cs800-ov150"
