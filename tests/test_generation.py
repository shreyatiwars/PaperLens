import json

import pytest

from paperlens.embeddings import HashingEmbedder
from paperlens.generation import AnswerGenerator
from paperlens.llm import ScriptedLLM
from paperlens.models import Chunk
from paperlens.retrieval import Retriever
from paperlens.store import ChunkStore

EMB = HashingEmbedder(dim=256)
TEXTS = [
    "In the user study MARG-S produced 3.7 good comments per paper.",
    "A single-agent baseline produced only 1.7 good comments per paper.",
    "Agents exchange messages with a leader agent to write the review.",
]
QUESTION = "How many good comments per paper did MARG-S produce in the user study?"


def reply(answerable: bool, answer: str) -> str:
    return json.dumps({"answerable": answerable, "answer": answer})


@pytest.fixture
def retriever(tmp_path):
    store = ChunkStore(tmp_path / "chroma", name="test-generation")
    chunks = [
        Chunk(
            chunk_id=f"marg::c{i:04d}",
            paper_id="marg",
            paper_title="MARG",
            section="7 User study",
            page_start=15,
            page_end=15,
            chunk_index=i,
            text=t,
        )
        for i, t in enumerate(TEXTS)
    ]
    store.add(chunks, EMB.embed_documents(TEXTS), source_hash="h")
    return Retriever(store, EMB, min_relevance=0.3)


def generator(retriever, *responses) -> AnswerGenerator:
    return AnswerGenerator(retriever, ScriptedLLM(list(responses)), k=3)


def test_answer_with_resolved_citations(retriever):
    gen = generator(retriever, reply(True, "MARG-S produced 3.7 good comments per paper [1]."))
    answer = gen.answer(QUESTION)

    assert answer.answerable and answer.refusal_reason is None
    assert answer.answer == "MARG-S produced 3.7 good comments per paper [S1]."  # normalized
    (citation,) = answer.citations
    assert citation.marker == "S1"
    assert citation.chunk_id == "marg::c0000" and citation.page_start == 15
    assert "3.7" in citation.snippet
    # the LLM got the retrieved chunks and a JSON schema
    call = gen.llm.calls[0]
    assert "3.7 good comments" in call["messages"][1]["content"]
    assert set(call["schema"]["properties"]) == {"answerable", "answer"}


def test_low_relevance_refuses_without_calling_llm(retriever):
    gen = generator(retriever)  # no scripted responses: any call would raise
    answer = gen.answer("What is the best sourdough bread recipe?")
    assert not answer.answerable and answer.refusal_reason == "low_relevance"
    assert gen.llm.calls == []


def test_model_says_not_in_sources(retriever):
    gen = generator(retriever, reply(False, "The sources do not mention reviewer pay."))
    answer = gen.answer("How much were MARG-S user study reviewers paid per comment?")
    assert answer.refusal_reason == "not_in_sources"
    assert answer.answer == "The sources do not mention reviewer pay." and answer.citations == []


def test_invented_citation_triggers_retry_with_feedback(retriever):
    gen = generator(
        retriever,
        reply(True, "It produced 3.7 comments [S9]."),
        reply(True, "It produced 3.7 comments [S1]."),
    )
    answer = gen.answer(QUESTION)
    assert answer.answerable and [c.marker for c in answer.citations] == ["S1"]
    feedback = gen.llm.calls[1]["messages"][-1]["content"]
    assert "cites S9, but only S1-S3 exist" in feedback


def test_invalid_json_then_success(retriever):
    gen = generator(retriever, "Sure! The answer is 3.7.", reply(True, "3.7 [S1]."))
    assert gen.answer(QUESTION).answerable
    assert "not valid JSON" in gen.llm.calls[1]["messages"][-1]["content"]


def test_gives_up_after_retries(retriever):
    gen = generator(retriever, reply(True, "No citations."), reply(True, "Still none."))
    answer = gen.answer(QUESTION)
    assert not answer.answerable and answer.refusal_reason == "generation_failed"
    assert len(gen.llm.calls) == 2


def test_multiple_citations_in_order_of_appearance(retriever):
    gen = generator(retriever, reply(True, "MARG-S: 3.7 [S1]. Baseline: 1.7 [S2]. Again [S1]."))
    assert [c.marker for c in gen.answer(QUESTION).citations] == ["S1", "S2"]
