import json

import pytest
from fastapi.testclient import TestClient

from paperlens.agent import Agent
from paperlens.api import Components, create_app
from paperlens.config import Settings
from paperlens.embeddings import HashingEmbedder
from paperlens.generation import AnswerGenerator
from paperlens.llm import ChatResponse, LLMError, ScriptedLLM, ToolCall
from paperlens.models import Chunk
from paperlens.retrieval import Retriever
from paperlens.store import ChunkStore
from paperlens.tools import PaperTools

EMB = HashingEmbedder(dim=256)
ROWS = [
    ("marg", "7.2 Total good comments", "MARG-S produced 3.7 good comments per paper."),
    ("rgpt", "4 Checklists", "GPT-4 verified NeurIPS checklist items with 86.6% accuracy."),
]


class DownLLM:
    name = "down"

    def chat(self, messages, *, schema=None, tools=None):
        raise LLMError("Cannot reach Ollama")


def make_client(tmp_path, llm, monkeypatch) -> TestClient:
    store = ChunkStore(tmp_path / "chroma", name="test-api")
    chunks = [
        Chunk(
            chunk_id=f"{p}::c{i:04d}",
            paper_id=p,
            paper_title=p.upper(),
            section=s,
            page_start=3,
            page_end=4,
            chunk_index=i,
            text=t,
        )
        for i, (p, s, t) in enumerate(ROWS)
    ]
    store.add(chunks, EMB.embed_documents([c.text for c in chunks]), source_hash="h")
    retriever = Retriever(store, EMB, min_relevance=0.3)
    tools = PaperTools(retriever, k=1)
    components = Components(
        settings=Settings(_env_file=None, ollama_url="http://127.0.0.1:9"),
        retriever=retriever,
        generator=AnswerGenerator(retriever, llm, k=2),
        agent=Agent(tools, llm),
        tools=tools,
    )
    monkeypatch.setattr("paperlens.api._ollama_reachable", lambda url: False)
    return TestClient(create_app(components))


def answer_json(text: str, answerable: bool = True) -> str:
    return json.dumps({"answerable": answerable, "answer": text})


@pytest.fixture
def client(tmp_path, monkeypatch):
    llm = ScriptedLLM([answer_json("MARG-S produced 3.7 good comments per paper [S1].")])
    with make_client(tmp_path, llm, monkeypatch) as c:
        yield c


def test_health_reports_index_and_llm(client):
    body = client.get("/health").json()
    assert body["indexed_chunks"] == 2
    assert body["llm_reachable"] is False and body["status"] == "degraded"


def test_papers_lists_sections(client):
    assert client.get("/papers").json() == [
        {
            "paper_id": "marg",
            "title": "MARG",
            "num_chunks": 1,
            "sections": ["7.2 Total good comments"],
        },
        {"paper_id": "rgpt", "title": "RGPT", "num_chunks": 1, "sections": ["4 Checklists"]},
    ]


def test_search_returns_scored_hits(client):
    body = client.post("/search", json={"query": "MARG-S good comments", "k": 1}).json()
    assert body["confident"] is True
    (hit,) = body["hits"]
    assert hit["chunk_id"] == "marg::c0000" and hit["page_start"] == 3
    assert hit["dense_score"] is not None and hit["bm25_score"] is not None


def test_ask_rag_returns_structured_answer(client):
    body = client.post("/ask", json={"question": "How many good comments did MARG-S make?"}).json()
    assert body["answerable"] is True
    assert body["answer"] == "MARG-S produced 3.7 good comments per paper [S1]."
    assert body["citations"][0]["chunk_id"] == "marg::c0000"
    assert body["citations"][0]["page_end"] == 4
    assert body["trace"] == []


def test_ask_off_topic_is_refused(client):
    body = client.post("/ask", json={"question": "best sourdough bread recipe"}).json()
    assert body["answerable"] is False and body["refusal_reason"] == "low_relevance"


def test_ask_agent_mode(tmp_path, monkeypatch):
    llm = ScriptedLLM(
        [
            ChatResponse(
                content="",
                tool_calls=[ToolCall("search_papers", {"query": "checklist accuracy GPT-4"})],
            ),
            ChatResponse(content="done"),
            answer_json("GPT-4 reached 86.6% accuracy [S1]."),
        ]
    )
    with make_client(tmp_path, llm, monkeypatch) as c:
        body = c.post(
            "/ask", json={"question": "How accurate was GPT-4 on checklists?", "mode": "agent"}
        ).json()
    assert body["answerable"] is True
    assert body["trace"][0]["tool"] == "search_papers"
    assert body["citations"][0]["paper_id"] == "rgpt"


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"question": "?"}, 422),  # too short
        ({"question": "How many comments?", "mode": "magic"}, 422),
        ({"question": "How many comments?", "paper_id": "nope"}, 404),
    ],
)
def test_ask_validation(client, payload, status):
    assert client.post("/ask", json=payload).status_code == status


def test_llm_down_is_503(tmp_path, monkeypatch):
    with make_client(tmp_path, DownLLM(), monkeypatch) as c:
        response = c.post("/ask", json={"question": "How many good comments did MARG-S make?"})
    assert response.status_code == 503
    assert "LLM unavailable" in response.json()["detail"]
