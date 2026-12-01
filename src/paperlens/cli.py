"""Command-line entry point: `paperlens <command>`.

Commands are added as the pipeline grows:
    paperlens inspect [--dir DIR] [--show N]       # what did ingestion + chunking produce?
    paperlens index [--rebuild]                    # embed chunks into Chroma (incremental)
    paperlens search "query" [-k N] [--paper ID]   # raw vector search over the index
"""

import argparse
import sys
from pathlib import Path

from paperlens.chunking import chunk_paper
from paperlens.config import get_settings
from paperlens.index import build_index, make_embedder, open_store
from paperlens.ingest import load_papers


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


def cmd_search(args: argparse.Namespace) -> None:
    settings = get_settings()
    embedder = make_embedder(settings)
    store = open_store(settings, embedder)
    if store.count() == 0:
        print("Index is empty: run `paperlens index` first.")
        return
    for rank, hit in enumerate(
        store.search(embedder.embed_query(args.query), k=args.k, paper_id=args.paper), start=1
    ):
        c = hit.chunk
        preview = c.text[:200] + ("..." if len(c.text) > 200 else "")
        print(f"{rank}. {hit.score:.3f}  [{c.chunk_id}] {c.section} p{c.page_start}-{c.page_end}")
        print(f"   {preview}")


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

    search = sub.add_parser("search", help="Vector search over indexed chunks")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--paper", help="Restrict to one paper id")
    search.set_defaults(func=cmd_search)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
