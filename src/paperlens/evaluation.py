"""Evaluation suite.

Question set (eval/questions.jsonl): each question has a kind --
  answerable    the papers contain the answer; `gold_phrases` are verbatim quotes, and
                any chunk containing one is a gold chunk. Phrases (not chunk ids) keep
                the labels valid across chunk sizes.
  unanswerable  on-topic but not covered by the papers -> should be refused
  off_topic     unrelated -> should be refused (ideally by the cheap retrieval gate)

Metrics:
  Retrieval (no LLM)  hit rate@k and MRR per retrieval mode, plus the retrieval gate's
                      refusal behaviour.
  Chunk size          the same retrieval metrics on separate indexes per chunk size.
  Generation (LLM)    refusal correctness, answer correctness (expected facts present),
                      citation accuracy (a cited chunk contains a gold phrase) and
                      faithfulness (an LLM judge checks each sentence against the
                      sources it cites).

Caveat recorded in the report: the judge is the same small local model that wrote the
answers, so faithfulness is a weak signal; citation accuracy and answer correctness
are deterministic and serve as a cross-check.
"""

import json
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from paperlens.config import Settings
from paperlens.embeddings import Embedder
from paperlens.index import build_index, count_truncated, embedding_text
from paperlens.llm import LLM
from paperlens.models import Answer, Chunk
from paperlens.prompts import format_source
from paperlens.retrieval import Mode, Reranker, Retriever
from paperlens.store import ChunkStore, collection_name

Kind = Literal["answerable", "unanswerable", "off_topic"]


class EvalQuestion(BaseModel):
    id: str
    question: str
    kind: Kind
    paper_id: str | None = None
    gold_phrases: list[str] = Field(default_factory=list)
    answer_all: list[str] = Field(default_factory=list)  # all must appear in the answer

    def is_gold(self, chunk: Chunk) -> bool:
        return any(p in chunk.text for p in self.gold_phrases)


def load_questions(path: str | Path) -> list[EvalQuestion]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]


# --- retrieval -------------------------------------------------------------------------


def first_gold_rank(chunks: Sequence[Chunk], question: EvalQuestion) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if question.is_gold(chunk):
            return rank
    return None


def retrieval_metrics(
    retriever: Retriever,
    questions: Sequence[EvalQuestion],
    mode: Mode = "hybrid",
    ks: Sequence[int] = (1, 3, 5),
    depth: int = 20,
) -> dict:
    """Hit rate@k and MRR over answerable questions whose gold text exists in the index."""
    answerable = [q for q in questions if q.kind == "answerable"]
    indexed = retriever.store.all_chunks()
    covered = [q for q in answerable if any(q.is_gold(c) for c in indexed)]
    ranks: dict[str, int | None] = {}
    for q in covered:
        hits = retriever.retrieve(q.question, k=depth, mode=mode).hits
        ranks[q.id] = first_gold_rank([h.chunk for h in hits], q)
    n = len(covered) or 1
    return {
        "mode": mode,
        "questions": len(covered),
        "not_in_index": [q.id for q in answerable if q not in covered],
        **{f"hit@{k}": sum(1 for r in ranks.values() if r and r <= k) / n for k in ks},
        "mrr": sum(1 / r for r in ranks.values() if r) / n,
        "ranks": ranks,
    }


def gate_metrics(retriever: Retriever, questions: Sequence[EvalQuestion]) -> dict:
    """How the retrieval relevance gate alone (no LLM) treats each kind of question."""
    out = {}
    for kind in ("answerable", "unanswerable", "off_topic"):
        qs = [q for q in questions if q.kind == kind]
        scores = {q.id: retriever.retrieve(q.question, k=1).best_dense_score for q in qs}
        refused = [qid for qid, s in scores.items() if s < retriever.min_relevance]
        out[kind] = {
            "n": len(qs),
            "refused_by_gate": len(refused) / (len(qs) or 1),
            "scores": scores,
        }
    return out


def chunk_size_experiment(
    settings: Settings,
    embedder: Embedder,
    sizes: Sequence[int],
    questions: Sequence[EvalQuestion],
    overlap_ratio: float = 0.1875,  # 150/800, the default ratio
    reranker: Reranker | None = None,
) -> list[dict]:
    rows = []
    for size in sizes:
        overlap = int(size * overlap_ratio)
        store = ChunkStore(settings.chroma_dir, name=collection_name(embedder.name, size, overlap))
        started = time.perf_counter()
        build_index(settings.papers_dir, store, embedder, size, overlap)
        lengths = [len(c.text) for c in store.all_chunks()]
        retriever = Retriever(
            store,
            embedder,
            reranker=reranker,
            candidates=settings.retrieval_candidates,
            min_relevance=settings.min_relevance,
        )
        metrics = retrieval_metrics(retriever, questions, mode="hybrid")
        rows.append(
            {
                "chunk_size": size,
                "overlap": overlap,
                "num_chunks": store.count(),
                "avg_chars": round(statistics.mean(lengths)) if lengths else 0,
                # Count over the whole collection, not just chunks embedded in this run.
                "truncated_chunks": count_truncated(
                    embedder, [embedding_text(c) for c in store.all_chunks()]
                ),
                "index_seconds": round(time.perf_counter() - started, 1),
                **{k: v for k, v in metrics.items() if k != "ranks"},
            }
        )
    return rows


# --- generation ------------------------------------------------------------------------


class SentenceVerdict(BaseModel):
    sentence: str
    supported: bool


class JudgeVerdict(BaseModel):
    verdicts: list[SentenceVerdict]


JUDGE_PROMPT = """\
You are a strict fact-checker. Below are SOURCES and an ANSWER that cites them with
markers like [S1]. For each sentence of the ANSWER, decide whether everything it states
is directly supported by the sources it cites. Paraphrase is fine; any claim not found
in the cited sources means supported=false.

{sources}

ANSWER:
{answer}

Return JSON: {{"verdicts": [{{"sentence": "...", "supported": true or false}}, ...]}}"""


def judge_faithfulness(judge: LLM, answer: Answer, chunks_by_id: dict[str, Chunk]) -> float | None:
    """Fraction of answer sentences the judge finds supported; None if the judge fails."""
    blocks = [
        format_source(int(c.marker[1:]), chunks_by_id[c.chunk_id])
        for c in answer.citations
        if c.chunk_id in chunks_by_id
    ]
    if not blocks:
        return None
    prompt = JUDGE_PROMPT.format(sources="\n\n".join(blocks), answer=answer.answer)
    response = judge.chat(
        [{"role": "user", "content": prompt}], schema=JudgeVerdict.model_json_schema()
    )
    try:
        verdicts = JudgeVerdict.model_validate_json(response.content).verdicts
    except ValidationError:
        return None
    if not verdicts:
        return None
    return sum(v.supported for v in verdicts) / len(verdicts)


def answer_correct(answer: Answer, question: EvalQuestion) -> bool:
    text = answer.answer.lower()
    return all(term.lower() in text for term in question.answer_all)


def generation_metrics(
    answer_fn: Callable[[str], Answer],
    questions: Sequence[EvalQuestion],
    chunks_by_id: dict[str, Chunk],
    judge: LLM | None = None,
    progress: Callable[[str], None] = lambda _msg: None,
) -> dict:
    """Run the full pipeline on every question and score refusals, correctness, grounding."""
    rows = []
    for i, q in enumerate(questions, start=1):
        started = time.perf_counter()
        answer = answer_fn(q.question)
        row = {
            "id": q.id,
            "kind": q.kind,
            "answerable": answer.answerable,
            "refusal_reason": answer.refusal_reason,
            "answer": answer.answer,
            "citations": [c.chunk_id for c in answer.citations],
            "tools": [t.tool for t in answer.trace],
            "seconds": round(time.perf_counter() - started, 1),
        }
        if q.kind == "answerable" and answer.answerable:
            cited = [chunks_by_id[cid] for cid in row["citations"] if cid in chunks_by_id]
            row["answer_correct"] = answer_correct(answer, q)
            row["citation_correct"] = any(q.is_gold(c) for c in cited)
            row["faithfulness"] = judge_faithfulness(judge, answer, chunks_by_id) if judge else None
        rows.append(row)
        status = "answered" if answer.answerable else answer.refusal_reason
        progress(f"[{i}/{len(questions)}] {q.id}: {status} ({row['seconds']}s)")

    def rate(kind: Kind, refused: bool) -> float:
        rs = [r for r in rows if r["kind"] == kind]
        return sum((not r["answerable"]) == refused for r in rs) / (len(rs) or 1)

    answered = [r for r in rows if r["kind"] == "answerable" and r["answerable"]]
    faith = [r["faithfulness"] for r in answered if r.get("faithfulness") is not None]
    n = len(answered) or 1
    return {
        "refusal": {
            "unanswerable_refused": rate("unanswerable", True),
            "off_topic_refused": rate("off_topic", True),
            "answerable_wrongly_refused": rate("answerable", True),
        },
        "answered": len(answered),
        "answer_correct": sum(r["answer_correct"] for r in answered) / n,
        "citation_correct": sum(r["citation_correct"] for r in answered) / n,
        "faithfulness": statistics.mean(faith) if faith else None,
        "judged": len(faith),
        "mean_seconds": statistics.mean(r["seconds"] for r in rows) if rows else 0,
        "rows": rows,
    }


# --- report ----------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def render_report(results: dict) -> str:
    lines = [
        "# PaperLens evaluation report",
        "",
        f"Generated {results['timestamp']} · {results['num_questions']} questions "
        f"({results['counts']}) · embedding `{results['embedding_model']}` · "
        f"LLM `{results['llm_model']}`",
        "",
        "## Retrieval (answerable questions, gold = chunk containing a verbatim quote)",
        "",
        "| mode | hit@1 | hit@3 | hit@5 | MRR |",
        "|---|---|---|---|---|",
    ]
    for m in results["retrieval"]:
        lines.append(
            f"| {m['mode']} | {_pct(m['hit@1'])} | {_pct(m['hit@3'])} | "
            f"{_pct(m['hit@5'])} | {m['mrr']:.2f} |"
        )
    gate = results["gate"]
    lines += [
        "",
        f"Relevance gate (threshold {results['min_relevance']}, no LLM): refuses "
        f"{_pct(gate['off_topic']['refused_by_gate'])} of off-topic, "
        f"{_pct(gate['unanswerable']['refused_by_gate'])} of unanswerable and "
        f"{_pct(gate['answerable']['refused_by_gate'])} of answerable questions.",
    ]
    if results.get("chunk_sizes"):
        lines += [
            "",
            "## Chunk size (hybrid retrieval)",
            "",
            "| chunk size | overlap | chunks | avg chars | >256 tokens "
            "| hit@1 | hit@3 | hit@5 | MRR |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in results["chunk_sizes"]:
            lines.append(
                f"| {r['chunk_size']} | {r['overlap']} | {r['num_chunks']} | {r['avg_chars']} | "
                f"{r['truncated_chunks']} | {_pct(r['hit@1'])} | {_pct(r['hit@3'])} | "
                f"{_pct(r['hit@5'])} | {r['mrr']:.2f} |"
            )
    for name, g in (results.get("generation") or {}).items():
        lines += [
            "",
            f"## Generation: {name}",
            "",
            "| metric | value |",
            "|---|---|",
            f"| unanswerable questions refused | {_pct(g['refusal']['unanswerable_refused'])} |",
            f"| off-topic questions refused | {_pct(g['refusal']['off_topic_refused'])} |",
            f"| answerable questions wrongly refused | "
            f"{_pct(g['refusal']['answerable_wrongly_refused'])} |",
            f"| answer contains expected facts | {_pct(g['answer_correct'])} "
            f"(of {g['answered']} answered) |",
            f"| a citation points to a gold chunk | {_pct(g['citation_correct'])} |",
            f"| faithfulness (LLM judge, sentence level) | {_pct(g['faithfulness'])} "
            f"({g['judged']} judged) |",
            f"| mean seconds per question | {g['mean_seconds']:.0f} |",
        ]
    lines += [
        "",
        "## Caveats",
        "",
        "- Small question set (hand-written from 3 papers); differences of one question "
        "move a metric by 5 percentage points or more.",
        "- Gold labels are verbatim phrases, so hit@k measures finding *the* passage that "
        "states the fact; another passage that paraphrases it counts as a miss.",
        "- The faithfulness judge is the same local model that generated the answers.",
    ]
    return "\n".join(lines) + "\n"


def save_results(results: dict, out_dir: str | Path, report_path: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eval-{results['timestamp'].replace(':', '').replace(' ', '_')}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(report_path).write_bytes(render_report(results).encode("utf-8"))
    return path


# --- orchestration ---------------------------------------------------------------------


def run_evaluation(
    settings: Settings,
    questions: Sequence[EvalQuestion],
    chunk_sizes: Sequence[int] = (),
    with_llm: bool = True,
    with_agent: bool = False,
    with_rerank: bool = True,
    with_judge: bool = True,
    progress: Callable[[str], None] = print,
) -> dict:
    from paperlens.agent import Agent  # local imports: heavy, only needed here
    from paperlens.generation import AnswerGenerator, make_llm
    from paperlens.index import make_embedder, open_store
    from paperlens.retrieval import CrossEncoderReranker
    from paperlens.tools import PaperTools

    embedder = make_embedder(settings)
    store = open_store(settings, embedder)
    build_index(settings.papers_dir, store, embedder, settings.chunk_size, settings.chunk_overlap)
    retriever = Retriever(
        store,
        embedder,
        candidates=settings.retrieval_candidates,
        min_relevance=settings.min_relevance,
    )

    results: dict = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        "num_questions": len(questions),
        "counts": {
            k: sum(q.kind == k for q in questions)
            for k in ("answerable", "unanswerable", "off_topic")
        },
        "embedding_model": embedder.name,
        "llm_model": settings.llm_model,
        "chunk_size": settings.chunk_size,
        "min_relevance": settings.min_relevance,
    }

    progress("retrieval metrics ...")
    results["retrieval"] = [
        retrieval_metrics(retriever, questions, mode=m) for m in ("dense", "bm25", "hybrid")
    ]
    if with_rerank:
        retriever.reranker = CrossEncoderReranker(settings.reranker_model)
        rerank = retrieval_metrics(retriever, questions, mode="hybrid")
        rerank["mode"] = "hybrid + rerank"
        results["retrieval"].append(rerank)
        retriever.reranker = None
    results["gate"] = gate_metrics(retriever, questions)

    if chunk_sizes:
        progress(f"chunk-size experiment {list(chunk_sizes)} ...")
        results["chunk_sizes"] = chunk_size_experiment(settings, embedder, chunk_sizes, questions)

    if with_llm:
        # Generation uses the configured pipeline, including the reranker when enabled.
        if settings.rerank:
            retriever.reranker = CrossEncoderReranker(settings.reranker_model)
        results["generation_reranked"] = settings.rerank
        llm = make_llm(settings)
        judge = llm if with_judge else None
        chunks_by_id = {c.chunk_id: c for c in store.all_chunks()}
        results["generation"] = {}
        generator = AnswerGenerator(retriever, llm, k=settings.top_k, mode=settings.retrieval_mode)
        progress("generation: rag ...")
        results["generation"]["rag"] = generation_metrics(
            generator.answer, questions, chunks_by_id, judge, progress
        )
        if with_agent:
            agent = Agent(
                PaperTools(retriever, k=settings.top_k), llm, max_steps=settings.agent_max_steps
            )
            progress("generation: agent ...")
            results["generation"]["agent"] = generation_metrics(
                agent.answer, questions, chunks_by_id, judge, progress
            )
    return results
