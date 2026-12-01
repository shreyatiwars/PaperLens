import json

import pytest

from paperlens.agent import Agent
from paperlens.embeddings import HashingEmbedder
from paperlens.llm import ChatResponse, ScriptedLLM, ToolCall
from paperlens.models import Chunk
from paperlens.retrieval import Retriever
from paperlens.store import ChunkStore
from paperlens.tools import PaperTools

EMB = HashingEmbedder(dim=256)
ROWS = [
    ("marg", "7.2 Total good comments", "MARG-S produced 3.7 good comments per paper."),
    ("marg", "6 Discussion and limitations", "MARG is expensive: many GPT-4 calls per paper."),
    ("rgpt", "4 Checklists", "GPT-4 verified NeurIPS checklist items with 86.6% accuracy."),
]


def call(name: str, **arguments) -> ChatResponse:
    return ChatResponse(content="", tool_calls=[ToolCall(name, arguments)])


def done(text: str = "I have enough evidence.") -> ChatResponse:
    return ChatResponse(content=text)


def final(answer: str, answerable: bool = True) -> str:
    return json.dumps({"answerable": answerable, "answer": answer})


@pytest.fixture
def tools(tmp_path):
    store = ChunkStore(tmp_path / "chroma", name="test-agent")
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
        for i, (p, s, t) in enumerate(ROWS)
    ]
    store.add(chunks, EMB.embed_documents([c.text for c in chunks]), source_hash="h")
    return PaperTools(Retriever(store, EMB, min_relevance=0.3), k=1)


def agent(tools, *responses, **kw) -> Agent:
    return Agent(tools, ScriptedLLM(list(responses)), **kw)


def test_search_then_answer_with_citation(tools):
    a = agent(
        tools,
        call("search_papers", query="MARG-S good comments per paper"),
        done(),
        final("MARG-S produced 3.7 good comments per paper [S1]."),
    )
    answer = a.answer("How many good comments did MARG-S produce?")
    assert answer.answerable
    assert answer.citations[0].chunk_id == "marg::c0000"
    # seed search with the user's wording, then the model's own search
    assert [s.tool for s in answer.trace] == ["search_papers", "search_papers"]
    assert answer.trace[0].arguments == {"query": "How many good comments did MARG-S produce?"}
    assert answer.trace[0].result_summary == "1 sources (S1)"
    # research phase offered tools and already showed the seed result; answer phase used
    # the JSON schema with the sources
    calls = a.llm.calls
    assert calls[0]["tools"] and calls[0]["schema"] is None
    assert calls[0]["messages"][-1]["role"] == "tool"
    assert calls[2]["schema"] and "3.7 good comments" in calls[2]["messages"][1]["content"]


def test_comparison_uses_sources_from_several_calls(tools):
    a = agent(
        tools,
        ChatResponse(
            content="",
            tool_calls=[
                ToolCall("search_papers", {"query": "MARG-S good comments"}),
                ToolCall("search_papers", {"query": "GPT-4 NeurIPS checklist accuracy"}),
            ],
        ),
        done(),
        final("MARG-S made 3.7 good comments [S1]; GPT-4 checked checklists at 86.6% [S2]."),
    )
    answer = a.answer("Compare MARG-S comment counts with GPT-4 checklist accuracy.")
    assert {c.paper_id for c in answer.citations} == {"marg", "rgpt"}
    assert len(answer.trace) == 3  # seed + two model searches


def test_get_section_and_tool_results_reach_the_model(tools):
    a = agent(
        tools,
        call("get_section", paper_id="marg", section="limitations"),
        done(),
        final("MARG needs many GPT-4 calls per paper [S1]."),
    )
    answer = a.answer("What are MARG's limitations?")
    assert answer.citations[0].section == "6 Discussion and limitations"
    tool_message = a.llm.calls[1]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_name"] == "get_section"
    assert '"source": "S1"' in tool_message["content"]


def test_list_papers_answer_cites_catalog(tools):
    a = agent(
        tools,
        call("list_papers"),
        done(),
        final("The index has two papers: MARG and RGPT [S1]."),
    )
    answer = a.answer("Which papers do you have?")
    assert answer.answerable and answer.citations[0].paper_id == "_catalog"


def test_seed_search_means_no_answer_from_memory(tools):
    a = agent(tools, done("I know this already."), final("3.7 good comments [S1]."))
    answer = a.answer("How many good comments did MARG-S produce per paper?")
    assert answer.answerable
    assert answer.trace[0].tool == "search_papers"
    assert answer.trace[0].arguments == {
        "query": "How many good comments did MARG-S produce per paper?"
    }


def test_off_topic_refuses_without_answer_call(tools):
    a = agent(tools, call("search_papers", query="sourdough bread recipe"), done())
    answer = a.answer("What is the best sourdough bread recipe?")
    assert answer.refusal_reason == "low_relevance"
    assert len(a.llm.calls) == 2  # no third (answer) call was made


def test_step_limit_and_duplicate_calls(tools):
    same = call("search_papers", query="MARG-S good comments")
    a = agent(tools, same, same, same, final("3.7 [S1]."), max_steps=3)
    answer = a.answer("How many good comments did MARG-S produce?")
    assert answer.answerable
    assert len(answer.trace) == 2  # seed + one model search; duplicates not re-executed
    assert "Already called" in a.llm.calls[2]["messages"][-1]["content"]


def test_tool_errors_are_fed_back(tools):
    a = agent(
        tools,
        call("get_section", paper_id="nope", section="1"),
        call("search_papers", query="GPT-4 NeurIPS checklist accuracy"),
        done(),
        final("86.6% accuracy [S1]."),
    )
    answer = a.answer("How accurate was GPT-4 on checklists?")
    assert answer.answerable
    assert answer.trace[1].result_summary.startswith("error: Unknown paper_id")
    assert "available_papers" in a.llm.calls[1]["messages"][-1]["content"]


def test_source_budget_limits_answer_prompt(tools):
    a = agent(
        tools,
        ChatResponse(
            content="",
            tool_calls=[
                ToolCall("search_papers", {"query": "MARG-S good comments"}),
                ToolCall("search_papers", {"query": "GPT-4 NeurIPS checklist accuracy"}),
            ],
        ),
        done(),
        final("3.7 [S1]."),
        max_source_chars=10,
    )
    a.answer("Compare.")
    answer_prompt = a.llm.calls[-1]["messages"][1]["content"]
    assert 'id="S1"' in answer_prompt and 'id="S2"' not in answer_prompt


def test_system_prompt_lists_paper_ids(tools):
    prompt = agent(tools).system_prompt()
    assert "- marg: MARG" in prompt and "- rgpt: RGPT" in prompt


def test_failed_model_calls_still_have_seed_evidence(tools):
    # Real llama3.1 behaviour: it guessed a paper id, its call failed, then it stopped.
    a = agent(
        tools,
        call("search_papers", query="good comments", paper_id="Liang et al. study"),
        done("I could not find it."),
        final("MARG-S produced 3.7 good comments per paper [S1]."),
    )
    answer = a.answer("How many good comments did MARG-S produce per paper?")
    assert answer.answerable
    assert [s.tool for s in answer.trace] == ["search_papers", "search_papers"]
    assert answer.trace[1].result_summary.startswith("error: Unknown paper_id")
