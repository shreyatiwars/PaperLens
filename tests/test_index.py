import pytest

from paperlens.embeddings import HashingEmbedder
from paperlens.index import build_index, embedding_text
from paperlens.models import Chunk
from paperlens.store import ChunkStore

EMB = HashingEmbedder(dim=128)


@pytest.fixture
def papers_dir(tmp_path, make_pdf):
    d = tmp_path / "papers"
    d.mkdir()
    make_pdf(d / "alpha.pdf", pages=[[("Abstract", "h"), "Agents write peer reviews."]])
    make_pdf(d / "beta.pdf", pages=[[("Abstract", "h"), "Models detect errors in proofs."]])
    return d


@pytest.fixture
def store(tmp_path):
    return ChunkStore(tmp_path / "chroma", name="test-index")


def run(papers_dir, store, **kw):
    return build_index(papers_dir, store, EMB, chunk_size=300, chunk_overlap=50, **kw)


def test_first_run_indexes_everything(papers_dir, store):
    report = run(papers_dir, store)
    assert sorted(report.indexed) == ["alpha", "beta"]
    assert store.count() == report.new_chunks > 0


def test_second_run_skips_unchanged(papers_dir, store):
    run(papers_dir, store)
    report = run(papers_dir, store)
    assert report.indexed == [] and sorted(report.skipped) == ["alpha", "beta"]


def test_changed_file_is_reindexed(papers_dir, store, make_pdf):
    run(papers_dir, store)
    make_pdf(papers_dir / "alpha.pdf", pages=[[("Abstract", "h"), "A new version."]])
    report = run(papers_dir, store)
    assert report.indexed == ["alpha"]
    assert "new version" in store.get_paper_chunks("alpha")[0].text


def test_removed_file_is_dropped(papers_dir, store):
    run(papers_dir, store)
    (papers_dir / "beta.pdf").unlink()
    report = run(papers_dir, store)
    assert report.removed == ["beta"]
    assert [p["paper_id"] for p in store.list_papers()] == ["alpha"]


def test_rebuild_forces_reindex(papers_dir, store):
    run(papers_dir, store)
    assert sorted(run(papers_dir, store, rebuild=True).indexed) == ["alpha", "beta"]


def test_indexed_papers_are_searchable(papers_dir, store):
    run(papers_dir, store)
    hit = store.search(EMB.embed_query("detect errors in proofs"), k=1)[0]
    assert hit.chunk.paper_id == "beta"


def test_embedding_text_adds_title_and_section():
    c = Chunk(
        chunk_id="x::c0000",
        paper_id="x",
        paper_title="MARG",
        section="6.3 Results",
        page_start=1,
        page_end=1,
        chunk_index=0,
        text="It outperforms all baselines.",
    )
    assert embedding_text(c) == "MARG | 6.3 Results\nIt outperforms all baselines."
