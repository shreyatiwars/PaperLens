"""Tools the agent can call: list_papers, search_papers, get_section.

Each tool has a Pydantic argument model, which gives us three things from one place:
the JSON schema advertised to the LLM, validation of the arguments it sends back,
and readable error messages when they are wrong.

Every chunk a tool returns is registered in a per-question `SourceRegistry` and gets
a global marker [S#], so citations stay valid across several tool calls. Tool errors
are returned to the model as results (so it can correct itself), never raised.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from paperlens.ingest import slugify
from paperlens.models import Chunk
from paperlens.retrieval import Retriever

CATALOG_PAPER_ID = "_catalog"


@dataclass
class SourceRegistry:
    """Chunks seen while answering one question, numbered S1..Sn in order of arrival."""

    chunks: list[Chunk] = field(default_factory=list)
    best_score: float = 0.0  # best top-1 cosine over all searches
    grounded: bool = False  # found something relevant (confident search, section, catalog)

    def add(self, chunk: Chunk) -> str:
        for i, existing in enumerate(self.chunks, start=1):
            if existing.chunk_id == chunk.chunk_id:
                return f"S{i}"
        self.chunks.append(chunk)
        return f"S{len(self.chunks)}"


class ListPapersArgs(BaseModel):
    pass


class SearchPapersArgs(BaseModel):
    query: str = Field(description="What to look for, phrased as a question or keywords")
    paper_id: str | None = Field(
        default=None, description="Optional paper id to search within (from list_papers)"
    )


class GetSectionArgs(BaseModel):
    paper_id: str = Field(description="Paper id from list_papers")
    section: str = Field(
        description="Section name or number, e.g. 'Introduction', '4.2', '6 Discussion'"
    )


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[BaseModel, SourceRegistry], dict[str, Any]]

    def spec(self) -> dict[str, Any]:
        """Tool definition in the OpenAI/Ollama function-calling format."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }


_SECTION_NUMBER = re.compile(r"^((?:\d{1,2}|[A-Z])(?:\.\d{1,2})*)\.?(?:\s+|$)")


def _split_heading(heading: str) -> tuple[str | None, str]:
    """'3.1 Methods' -> ('3.1', 'methods');  'Abstract' -> (None, 'abstract')."""
    match = _SECTION_NUMBER.match(heading.strip())
    if not match:
        return None, heading.strip().lower()
    return match.group(1), heading[match.end() :].strip().lower()


def match_sections(requested: str, sections: list[str]) -> list[str]:
    """Sections matching a request, including subsections of a matched parent.

    '2', '2 Related work' and 'related work' all return ['2.1 ...', '2.2 ...'] even when
    the parent heading has no text of its own.
    """
    number, title = _split_heading(requested)
    if not number and title:  # 'related work' -> find its number via an exact title match
        for s in sections:
            s_number, s_title = _split_heading(s)
            if s_title == title:
                number = s_number
                if number is None:
                    return [s]
                break
    if number:
        found = [
            s
            for s in sections
            if (n := _split_heading(s)[0]) and (n == number or n.startswith(number + "."))
        ]
        if found:
            return found
    return [s for s in sections if title and title in s.lower()]


class PaperTools:
    def __init__(self, retriever: Retriever, k: int = 5, max_section_chars: int = 6000) -> None:
        self.retriever = retriever
        self.store = retriever.store
        self.k = k
        self.max_section_chars = max_section_chars
        self._sections: dict[str, list[str]] = {}
        self.tools = {
            t.name: t
            for t in [
                Tool(
                    "list_papers",
                    "List the indexed papers with their ids, titles and section names.",
                    ListPapersArgs,
                    self._list_papers,
                ),
                Tool(
                    "search_papers",
                    "Search the papers for passages relevant to a query. Returns numbered "
                    "sources. Use for specific facts, numbers, methods or findings.",
                    SearchPapersArgs,
                    self._search_papers,
                ),
                Tool(
                    "get_section",
                    "Read one section of a paper (subsections included). Use for summaries "
                    "of a part of a paper, e.g. its limitations or method.",
                    GetSectionArgs,
                    self._get_section,
                ),
            ]
        }

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self.tools.values()]

    def execute(
        self, name: str, arguments: dict[str, Any], registry: SourceRegistry
    ) -> tuple[str, str]:
        """Run a tool. Returns (content for the model as JSON, one-line summary for the trace)."""
        tool = self.tools.get(name)
        if tool is None:
            result = {"error": f"Unknown tool '{name}'. Available: {', '.join(self.tools)}."}
        else:
            try:
                args = tool.args_model.model_validate(arguments or {})
            except ValidationError as exc:
                details = "; ".join(
                    f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
                )
                result = {"error": f"Invalid arguments for {name}: {details}"}
            else:
                result = tool.run(args, registry)
        return json.dumps(result, ensure_ascii=False), _summarize(result)

    # --- tool implementations -------------------------------------------------------

    def sections_of(self, paper_id: str) -> list[str]:
        if paper_id not in self._sections:
            chunks = self.store.get_paper_chunks(paper_id)
            self._sections[paper_id] = list(dict.fromkeys(c.section for c in chunks))
        return self._sections[paper_id]

    def _list_papers(self, _args: ListPapersArgs, registry: SourceRegistry) -> dict[str, Any]:
        papers = [
            {
                "paper_id": p["paper_id"],
                "title": p["title"],
                "sections": self.sections_of(p["paper_id"]),
            }
            for p in self.store.list_papers()
        ]
        # The catalog itself becomes a citable source, so "which papers do you have?"
        # can be answered with a citation like any other question.
        listing = "\n".join(f"- {p['title']} (id: {p['paper_id']})" for p in papers)
        marker = registry.add(
            Chunk(
                chunk_id=f"{CATALOG_PAPER_ID}::papers",
                paper_id=CATALOG_PAPER_ID,
                paper_title="PaperLens index",
                section="Indexed papers",
                page_start=1,
                page_end=1,
                chunk_index=0,
                text=f"The index contains {len(papers)} papers:\n{listing}",
            )
        )
        registry.grounded = True
        return {"source": marker, "papers": papers}

    def _search_papers(self, args: SearchPapersArgs, registry: SourceRegistry) -> dict[str, Any]:
        paper_id = None
        if args.paper_id:
            paper_id = self.resolve_paper_id(args.paper_id)
            if paper_id is None:
                return self._unknown_paper(args.paper_id)
        result = self.retriever.retrieve(args.query, k=self.k, paper_id=paper_id)
        registry.best_score = max(registry.best_score, result.best_dense_score)
        if not result.confident:
            return {
                "low_relevance": True,
                "message": "No passage is relevant enough to this query.",
                "results": [],
            }
        registry.grounded = True
        return {
            "low_relevance": False,
            "results": [_source(registry, h.chunk) for h in result.hits],
        }

    def _get_section(self, args: GetSectionArgs, registry: SourceRegistry) -> dict[str, Any]:
        paper_id = self.resolve_paper_id(args.paper_id)
        if paper_id is None:
            return self._unknown_paper(args.paper_id)
        sections = self.sections_of(paper_id)
        wanted = match_sections(args.section, sections)
        if not wanted:
            return {
                "error": f"No section matching '{args.section}' in {paper_id}.",
                "available_sections": sections,
            }
        chunks = [c for c in self.store.get_paper_chunks(paper_id) if c.section in wanted]
        results, used, truncated = [], 0, False
        for chunk in chunks:
            if results and used + len(chunk.text) > self.max_section_chars:
                truncated = True
                break
            results.append(_source(registry, chunk))
            used += len(chunk.text)
        registry.grounded = True
        return {"sections": wanted, "truncated": truncated, "results": results}

    def resolve_paper_id(self, value: str) -> str | None:
        """Map what the model wrote to a real paper id, or None if ambiguous/unknown.

        Small models often pass a short name ('MARG') or a title instead of the exact
        id. Accept an exact id, a unique substring of an id or title, or a unique best
        word overlap with the title; anything ambiguous is an error the model can fix.
        """
        papers = self.store.list_papers()
        ids = [p["paper_id"] for p in papers]
        if value in ids:
            return value
        wanted = slugify(value)
        if wanted in ids:
            return wanted
        names = {p["paper_id"]: f"{p['paper_id']}-{slugify(p['title'])}" for p in papers}
        substring = [pid for pid, name in names.items() if wanted != "paper" and wanted in name]
        if len(substring) == 1:
            return substring[0]
        words = {w for w in wanted.split("-") if len(w) > 2}
        overlap = sorted(
            ((len(words & set(name.split("-"))), pid) for pid, name in names.items()),
            reverse=True,
        )
        if overlap and overlap[0][0] > 0 and (len(overlap) == 1 or overlap[0][0] > overlap[1][0]):
            return overlap[0][1]
        return None

    def _unknown_paper(self, paper_id: str) -> dict[str, Any]:
        return {
            "error": f"Unknown paper_id '{paper_id}'. Use one of the ids below.",
            "available_papers": [
                {"paper_id": p["paper_id"], "title": p["title"]} for p in self.store.list_papers()
            ],
        }


def _source(registry: SourceRegistry, c: Chunk) -> dict[str, Any]:
    pages = str(c.page_start) if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"
    return {
        "source": registry.add(c),
        "paper_id": c.paper_id,
        "paper_title": c.paper_title,
        "section": c.section,
        "pages": pages,
        "text": c.text,
    }


def _summarize(result: dict[str, Any]) -> str:
    if "error" in result:
        return f"error: {result['error']}"
    if "papers" in result:
        return f"{len(result['papers'])} papers"
    sources = [r["source"] for r in result.get("results", [])]
    if result.get("low_relevance"):
        return "no relevant passages"
    prefix = f"sections {result['sections']}: " if "sections" in result else ""
    return f"{prefix}{len(sources)} sources ({', '.join(sources)})"
