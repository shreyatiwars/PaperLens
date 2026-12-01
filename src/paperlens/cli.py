"""Command-line entry point: `paperlens <command>`.

Commands are added as the pipeline grows. For now:
    paperlens inspect [--dir DIR] [--show N]   # what did ingestion + chunking produce?
"""

import argparse
import sys
from pathlib import Path

from paperlens.chunking import chunk_paper
from paperlens.config import get_settings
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

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
