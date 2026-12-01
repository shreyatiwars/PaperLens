import json

import pytest

from paperlens.config import Settings
from paperlens.embeddings import HashingEmbedder
from paperlens.evaluation import (
    EvalQuestion,
    chunk_size_experiment,
    first_gold_rank,
    gate_metrics,
    generation_metrics,
    judge_faithfulness,
    load_questions,
    render_report,
    retrieval_metrics,
)
from paperlens.llm import ScriptedLLM
from paperlens.models import Answer, Chunk, Citation
from paperlens.retrieval import Retriever
from paperlens.store import ChunkStore

EMB = HashingEmbedder(dim=256)
TEXTS = [
    "MARG-S produced 3.7 good comments per paper in the user study.",
    "Agents exchange messages with a leader agent.",
    "GPT-4 verified NeurIPS checklist items with 86.6% accuracy.",
]
Q_MARG = EvalQuestion(
    id="marg",
    question="How many good comments did MARG-S produce per paper?",
    kind="answerable",
    gold_phrases=["3.7 good comments"],
    answer_all=["3.7"],
)
Q_GPT = EvalQuestion(
    id="gpt",
    question="What NeurIPS checklist accuracy did GPT-4 reach?",
    kind="answerable",
    gold_phrases=["86.6% accuracy"],
    answer_all=["86.6"],
)
Q_MISSING = EvalQuestion(
    id="missing",
    question="What is MARG's budget?",
    kind="answerable",
    gold_phrases=["not in any chunk"],
)
Q_OFF = EvalQuestion(id="off", question="best sourdough bread recipe", kind="off_topic")


def chunk(i: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"p::c{i:04d}",
        paper_id="p",
        paper_title="P",
        section="S",
        page_start=1,
        page_end=1,
        chunk_index=i,
        text=text,
    )


@pytest.fixture
def retriever(tmp_path):
    store = ChunkStore(tmp_path / "chroma", name="test-eval")
    chunks = [chunk(i, t) for i, t in enumerate(TEXTS)]
    store.add(chunks, EMB.embed_documents(TEXTS), source_hash="h")
    return Retriever(store, EMB, min_relevance=0.3)


def answer(text: str, chunk_ids: list[str], answerable: bool = True) -> Answer:
    return Answer(
        question="q",
        answerable=answerable,
        answer=text,
        retrieval_score=0.5,
        model="m",
        refusal_reason=None if answerable else "not_in_sources",
        citations=[
            Citation(
                marker=f"S{i}",
                chunk_id=cid,
                paper_id="p",
                paper_title="P",
                section="S",
                page_start=1,
                page_end=1,
                snippet="",
            )
            for i, cid in enumerate(chunk_ids, start=1)
        ],
    )


def test_load_questions(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(Q_MARG.model_dump_json() + "\n\n" + Q_OFF.model_dump_json() + "\n")
    assert [q.id for q in load_questions(path)] == ["marg", "off"]


def test_first_gold_rank():
    chunks = [chunk(0, "nothing"), chunk(1, "it made 3.7 good comments")]
    assert first_gold_rank(chunks, Q_MARG) == 2
    assert first_gold_rank(chunks[:1], Q_MARG) is None


def test_retrieval_metrics(retriever):
    m = retrieval_metrics(retriever, [Q_MARG, Q_GPT, Q_MISSING, Q_OFF], mode="hybrid")
    assert m["questions"] == 2 and m["not_in_index"] == ["missing"]
    assert m["hit@1"] == 1.0 and m["mrr"] == 1.0
    assert m["ranks"] == {"marg": 1, "gpt": 1}


def test_gate_metrics(retriever):
    g = gate_metrics(retriever, [Q_MARG, Q_OFF])
    assert g["off_topic"]["refused_by_gate"] == 1.0
    assert g["answerable"]["refused_by_gate"] == 0.0


def test_generation_metrics_scores_each_dimension():
    chunks_by_id = {c.chunk_id: c for c in (chunk(i, t) for i, t in enumerate(TEXTS))}
    replies = {
        Q_MARG.question: answer("MARG-S made 3.7 good comments [S1].", ["p::c0000"]),
        # right fact, but cites the wrong chunk
        Q_GPT.question: answer("Accuracy was 86.6% [S1].", ["p::c0001"]),
        Q_OFF.question: answer("No.", [], answerable=False),
    }
    judge = ScriptedLLM(
        [
            json.dumps({"verdicts": [{"sentence": "s", "supported": True}]}),
            json.dumps({"verdicts": [{"sentence": "s", "supported": False}]}),
        ]
    )
    g = generation_metrics(replies.__getitem__, [Q_MARG, Q_GPT, Q_OFF], chunks_by_id, judge)
    assert g["refusal"] == {
        "unanswerable_refused": 0.0,  # no unanswerable questions in this set -> 0/1
        "off_topic_refused": 1.0,
        "answerable_wrongly_refused": 0.0,
    }
    assert g["answered"] == 2 and g["answer_correct"] == 1.0
    assert g["citation_correct"] == 0.5
    assert g["faithfulness"] == 0.5 and g["judged"] == 2
    judge_prompt = judge.calls[0]["messages"][0]["content"]
    assert '<source id="S1"' in judge_prompt and "3.7 good comments" in judge_prompt


def test_judge_failure_is_none():
    chunks_by_id = {"p::c0000": chunk(0, TEXTS[0])}
    bad_judge = ScriptedLLM(["not json"])
    assert judge_faithfulness(bad_judge, answer("x [S1].", ["p::c0000"]), chunks_by_id) is None


def test_chunk_size_experiment_builds_separate_indexes(tmp_path, make_pdf):
    papers = tmp_path / "papers"
    papers.mkdir()
    # Several short blocks: insert_textbox silently drops text that overflows its box.
    blocks = [
        " ".join(f"Sentence {b}.{i} describes the method in detail." for i in range(4))
        for b in range(5)
    ]
    make_pdf(
        papers / "p.pdf", pages=[[("1 Method", "h"), *blocks, "MARG-S made 3.7 good comments."]]
    )
    settings = Settings(
        _env_file=None, papers_dir=papers, chroma_dir=tmp_path / "chroma", min_relevance=0.0
    )
    q = EvalQuestion(
        id="q", question="3.7 good comments", kind="answerable", gold_phrases=["3.7 good comments"]
    )
    rows = chunk_size_experiment(settings, EMB, [200, 600], [q])
    assert [r["chunk_size"] for r in rows] == [200, 600]
    assert rows[0]["num_chunks"] > rows[1]["num_chunks"]
    assert all(r["hit@5"] == 1.0 for r in rows)


def test_render_report_has_all_sections():
    results = {
        "timestamp": "2026-12-01 12:00",
        "num_questions": 3,
        "counts": {"answerable": 2},
        "embedding_model": "e",
        "llm_model": "l",
        "min_relevance": 0.4,
        "retrieval": [{"mode": "hybrid", "hit@1": 0.5, "hit@3": 1.0, "hit@5": 1.0, "mrr": 0.75}],
        "gate": {k: {"refused_by_gate": 0.0} for k in ("answerable", "unanswerable", "off_topic")},
        "chunk_sizes": [
            {
                "chunk_size": 400,
                "overlap": 75,
                "num_chunks": 10,
                "avg_chars": 350,
                "truncated_chunks": 0,
                "hit@1": 1,
                "hit@3": 1,
                "hit@5": 1,
                "mrr": 1,
            }
        ],
        "generation": {
            "rag": {
                "refusal": {
                    "unanswerable_refused": 1,
                    "off_topic_refused": 1,
                    "answerable_wrongly_refused": 0,
                },
                "answered": 2,
                "answer_correct": 1,
                "citation_correct": 1,
                "faithfulness": None,
                "judged": 0,
                "mean_seconds": 12,
            }
        },
    }
    report = render_report(results)
    for heading in ("## Retrieval", "## Chunk size", "## Generation: rag", "## Caveats"):
        assert heading in report
    assert "| hybrid | 50% | 100% | 100% | 0.75 |" in report
