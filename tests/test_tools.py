import json

import pytest

from paperlens.embeddings import HashingEmbedder
from paperlens.models import Chunk
from paperlens.retrieval import Retriever
from paperlens.store import ChunkStore
from paperlens.tools import PaperTools, SourceRegistry, match_sections

EMB = HashingEmbedder(dim=256)

SECTIONS = [
    "Abstract",
    "1 Introduction",
    "2.1 Review generation",
    "2.2 Multi-agent modeling",
    "6 Discussion and limitations",
    "A.1 MARG-S",
]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("Abstract", ["Abstract"]),
        ("introduction", ["1 Introduction"]),
        ("1", ["1 Introduction"]),
        ("2", ["2.1 Review generation", "2.2 Multi-agent modeling"]),  # parent w/o own text
        ("2.2", ["2.2 Multi-agent modeling"]),
        ("limitations", ["6 Discussion and limitations"]),  # substring of the title
        ("A", ["A.1 MARG-S"]),
        ("Conclusion", []),
    ],
)
def test_match_sections(requested, expected):
    assert match_sections(requested, SECTIONS) == expected


@pytest.fixture
def tools(tmp_path):
    store = ChunkStore(tmp_path / "chroma", name="test-tools")
    rows = [
        ("marg", "1 Introduction", "MARG-S produced 3.7 good comments per paper in the study."),
        ("marg", "2.1 Review generation", "Prior work generates reviews with a single model."),
        ("marg", "2.2 Multi-agent modeling", "Multiple agents can debate to improve answers."),
        ("rgpt", "4 Checklists", "GPT-4 verified NeurIPS checklist items with 86.6% accuracy."),
    ]
    chunks = [
        Chunk(
            chunk_id=f"{p}::c{i:04d}",
            paper_id=p,
            paper_title=p.upper(),
            section=s,
            page_start=i + 1,
            page_end=i + 1,
            chunk_index=i,
            text=t,
        )
        for i, (p, s, t) in enumerate(rows)
    ]
    store.add(chunks, EMB.embed_documents([c.text for c in chunks]), source_hash="h")
    return PaperTools(Retriever(store, EMB, min_relevance=0.3), k=2)


def run(tools, name, args, registry=None):
    registry = registry or SourceRegistry()
    content, summary = tools.execute(name, args, registry)
    return json.loads(content), summary, registry


def test_specs_are_function_definitions(tools):
    specs = {s["function"]["name"]: s for s in tools.specs()}
    assert set(specs) == {"list_papers", "search_papers", "get_section"}
    params = specs["get_section"]["function"]["parameters"]
    assert params["required"] == ["paper_id", "section"]
    assert "description" in params["properties"]["section"]


def test_list_papers_is_a_citable_source(tools):
    result, summary, registry = run(tools, "list_papers", {})
    assert [p["paper_id"] for p in result["papers"]] == ["marg", "rgpt"]
    assert result["papers"][0]["sections"][0] == "1 Introduction"
    assert result["source"] == "S1" and "MARG (id: marg)" in registry.chunks[0].text
    assert registry.grounded and summary == "2 papers"


def test_search_registers_global_sources(tools):
    registry = SourceRegistry()
    first, _, _ = run(tools, "search_papers", {"query": "MARG-S good comments"}, registry)
    second, summary, _ = run(
        tools, "search_papers", {"query": "GPT-4 checklist accuracy"}, registry
    )
    assert first["results"][0]["source"] == "S1"
    assert second["results"][0]["paper_id"] == "rgpt"
    # the same chunk keeps its number; new chunks continue the sequence
    ids = [c.chunk_id for c in registry.chunks]
    assert len(ids) == len(set(ids))
    assert summary.startswith("2 sources")
    assert registry.grounded and registry.best_score > 0.3


def test_search_low_relevance(tools):
    result, summary, registry = run(tools, "search_papers", {"query": "sourdough bread recipe"})
    assert result["low_relevance"] and result["results"] == []
    assert summary == "no relevant passages" and not registry.grounded


def test_get_section_includes_subsections(tools):
    result, summary, registry = run(tools, "get_section", {"paper_id": "marg", "section": "2"})
    assert result["sections"] == ["2.1 Review generation", "2.2 Multi-agent modeling"]
    assert [r["source"] for r in result["results"]] == ["S1", "S2"]
    assert not result["truncated"]


def test_get_section_respects_char_budget(tools):
    tools.max_section_chars = 10
    result, _, _ = run(tools, "get_section", {"paper_id": "marg", "section": "2"})
    assert len(result["results"]) == 1 and result["truncated"]


@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        ("get_section", {"paper_id": "nope", "section": "1"}, "Unknown paper_id 'nope'"),
        ("get_section", {"paper_id": "marg", "section": "Conclusion"}, "No section matching"),
        ("get_section", {"paper_id": "marg"}, "Invalid arguments for get_section: section"),
        ("search_papers", {"query": "x", "paper_id": "nope"}, "Unknown paper_id"),
        ("delete_everything", {}, "Unknown tool 'delete_everything'"),
    ],
)
def test_errors_are_returned_not_raised(tools, name, args, expected):
    result, summary, _ = run(tools, name, args)
    assert expected in result["error"] and summary.startswith("error:")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("marg", "marg"),
        ("MARG", "marg"),  # case
        ("RGPT checklist paper", "rgpt"),  # unique word overlap
        ("1", None),
        ("unknown study", None),
    ],
)
def test_resolve_paper_id(tools, value, expected):
    assert tools.resolve_paper_id(value) == expected


def test_search_accepts_approximate_paper_id(tools):
    result, _, _ = run(tools, "search_papers", {"query": "good comments", "paper_id": "MARG"})
    assert result["results"][0]["paper_id"] == "marg"


def test_unknown_paper_error_lists_titles(tools):
    result, _, _ = run(tools, "get_section", {"paper_id": "1", "section": "Limitations"})
    assert {"paper_id": "marg", "title": "MARG"} in result["available_papers"]
