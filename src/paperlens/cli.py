"""Command-line entry point: `paperlens <command>`.

Commands are added as the pipeline grows:
    paperlens inspect [--dir DIR] [--show N]       # what did ingestion + chunking produce?
    paperlens index [--rebuild]                    # embed chunks into Chroma (incremental)
    paperlens search "query" [-k N] [--paper ID] [--mode dense|bm25|hybrid] [--rerank]
    paperlens ask "question" [--paper ID] [--json] [--agent]  # cited answer (agent: tools)
    paperlens eval [--no-llm] [--agent] [--chunk-sizes 400,800,1200]  # evaluation report
"""

import argparse
import json
import sys
from pathlib import Path

from paperlens.agent import build_agent
from paperlens.chunking import chunk_paper
from paperlens.config import get_settings
from paperlens.generation import build_generator
from paperlens.index import build_index, make_embedder, open_store
from paperlens.ingest import load_papers
from paperlens.llm import LLMError
from paperlens.retrieval import build_retriever


def cmd_ask(args: argparse.Namespace) -> None:
    settings = get_settings()
    answerer = build_agent(settings) if args.agent else build_generator(settings)
    store = answerer.tools.store if args.agent else answerer.retriever.store
    if store.count() == 0:
        print("Index is empty: run `paperlens index` first.")
        return
    try:
        answer = answerer.answer(args.question, paper_id=args.paper)
    except LLMError as exc:
        print(f"LLM error: {exc}")
        raise SystemExit(1) from exc

    if args.json:
        print(answer.model_dump_json(indent=2))
        return
    status = "answer" if answer.answerable else f"refused ({answer.refusal_reason})"
    print(f"[{status}, retrieval score {answer.retrieval_score:.2f}, model {answer.model}]\n")
    for step in answer.trace:
        print(f"  tool: {step.tool}({json.dumps(step.arguments)}) -> {step.result_summary}")
    if answer.trace:
        print()
    print(answer.answer)
    if answer.citations:
        print("\nSources:")
        for c in answer.citations:
            pages = f"p.{c.page_start}" + (f"-{c.page_end}" if c.page_end != c.page_start else "")
            print(f"  [{c.marker}] {c.paper_title} - {c.section}, {pages}  ({c.chunk_id})")


def cmd_eval(args: argparse.Namespace) -> None:
    from paperlens.evaluation import load_questions, run_evaluation, save_results

    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    sizes = [int(s) for s in args.chunk_sizes.split(",")] if args.chunk_sizes else []
    results = run_evaluation(
        get_settings(),
        questions,
        chunk_sizes=sizes,
        with_llm=not args.no_llm,
        with_agent=args.agent,
        with_rerank=not args.no_rerank,
        with_judge=not args.no_judge,
        progress=lambda msg: print(msg, flush=True),
    )
    path = save_results(results, args.out, args.report)
    print(f"\nresults: {path}\nreport:  {args.report}\n")
    print(Path(args.report).read_text(encoding="utf-8"))


def cmd_inspect(args: argparse.Namespace) -> None:
    settings = get_settings()
    directory = Path(args.dir or settings.papers_dir)
    papers = load_papers(directory)
    if not papers:
        print(f"No PDFs found in {directory}")
        return

    for paper in papers:
        chunks = chunk_paper(paper, settings.chunk_size, settings.chunk_overlap)
        lengths = [len(c.text) for c in chunks] or [0]
        print(f"\n== {paper.paper_id}  ({paper.num_pages} pages)")
        print(f"   title:    {paper.title}")
        print(f"   sections: {len(paper.sections)} -> {', '.join(paper.sections[:12])}")
        print(
            f"   chunks:   {len(chunks)}  "
            f"(chars min/avg/max {min(lengths)}/{sum(lengths) // len(lengths)}/{max(lengths)})"
        )
        for c in chunks[: args.show]:
            preview = c.text[:160] + ("..." if len(c.text) > 160 else "")
            print(f"   [{c.chunk_id}] {c.section} p{c.page_start}-{c.page_end}: {preview}")


def cmd_index(args: argparse.Namespace) -> None:
    settings = get_settings()
    embedder = make_embedder(settings)
    store = open_store(settings, embedder)
    report = build_index(
        settings.papers_dir,
        store,
        embedder,
        settings.chunk_size,
        settings.chunk_overlap,
        rebuild=args.rebuild,
    )
    print(f"collection: {store.name}  ({store.count()} chunks total)")
    print(f"indexed:    {', '.join(report.indexed) or '-'}  (+{report.new_chunks} chunks)")
    print(f"skipped:    {', '.join(report.skipped) or '-'}  (unchanged)")
    print(f"removed:    {', '.join(report.removed) or '-'}")
    if report.truncated_chunks:
        print(f"WARNING: {report.truncated_chunks} chunks exceed the model's token limit")


def _fmt(score: float | None) -> str:
    return "  -  " if score is None else f"{score:5.2f}"


def cmd_search(args: argparse.Namespace) -> None:
    overrides = {"rerank": True} if args.rerank else {}
    settings = get_settings().model_copy(update=overrides)
    retriever = build_retriever(settings)
    if retriever.store.count() == 0:
        print("Index is empty: run `paperlens index` first.")
        return
    mode = args.mode or settings.retrieval_mode
    result = retriever.retrieve(args.query, k=args.k, paper_id=args.paper, mode=mode)

    verdict = "confident" if result.confident else "LOW RELEVANCE: would refuse"
    print(
        f"mode={mode} rerank={settings.rerank}  best cosine {result.best_dense_score:.3f} "
        f"(threshold {settings.min_relevance}) -> {verdict}"
    )
    print("rank  score  cosine  bm25  rerank  chunk")
    for rank, hit in enumerate(result.hits, start=1):
        c = hit.chunk
        print(
            f"{rank:>4}  {hit.score:.3f}  {_fmt(hit.dense_score)}  {_fmt(hit.bm25_score)}  "
            f"{_fmt(hit.rerank_score)}  [{c.chunk_id}] {c.section} p{c.page_start}-{c.page_end}"
        )
        if args.text:
            print(f"      {c.text[:240]}{'...' if len(c.text) > 240 else ''}")


def main(argv: list[str] | None = None) -> None:
    # Windows consoles default to a legacy code page; papers are full of curly quotes.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="paperlens")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="Show sections and chunks for each PDF")
    inspect.add_argument("--dir", help="Folder of PDFs (default: settings.papers_dir)")
    inspect.add_argument("--show", type=int, default=3, help="Chunks to preview per paper")
    inspect.set_defaults(func=cmd_inspect)

    index = sub.add_parser("index", help="Embed chunks into the vector store")
    index.add_argument("--rebuild", action="store_true", help="Re-embed even unchanged papers")
    index.set_defaults(func=cmd_index)

    search = sub.add_parser("search", help="Retrieve chunks for a question")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--paper", help="Restrict to one paper id")
    search.add_argument("--mode", choices=["dense", "bm25", "hybrid"])
    search.add_argument("--rerank", action="store_true", help="Rerank with the cross-encoder")
    search.add_argument("--text", action="store_true", help="Print chunk text previews")
    search.set_defaults(func=cmd_search)

    ask = sub.add_parser("ask", help="Answer a question from the papers, with citations")
    ask.add_argument("question")
    ask.add_argument("--paper", help="Restrict to one paper id")
    ask.add_argument("--json", action="store_true", help="Print the structured JSON answer")
    ask.add_argument("--agent", action="store_true", help="Let the LLM call tools to research")
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="Run the evaluation suite and write a report")
    ev.add_argument("--questions", default="eval/questions.jsonl")
    ev.add_argument("--out", default="eval/results", help="Folder for raw JSON results")
    ev.add_argument("--report", default="eval/report.md", help="Markdown report path")
    ev.add_argument("--chunk-sizes", help="Comma-separated sizes, e.g. 400,800,1200")
    ev.add_argument("--no-llm", action="store_true", help="Retrieval metrics only (fast)")
    ev.add_argument("--agent", action="store_true", help="Also evaluate the agent")
    ev.add_argument("--no-rerank", action="store_true", help="Skip the cross-encoder mode")
    ev.add_argument("--no-judge", action="store_true", help="Skip LLM-judged faithfulness")
    ev.add_argument("--limit", type=int, help="Only the first N questions")
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
