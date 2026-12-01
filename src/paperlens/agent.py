"""Tool-calling agent: the LLM decides what to look up, then answers with citations.

Two phases:
1. Research: the model calls tools (list_papers / search_papers / get_section) until it
   replies without a tool call, or `max_steps` rounds are used up. Every chunk a tool
   returns is registered as a numbered source [S#].
2. Answer: a fresh, grounded prompt with all gathered sources and the JSON schema --
   the same validated generation as single-shot RAG (`complete_with_citations`).

Why not let the model answer inside the tool loop? Mixing tool calls and structured
output in one call is fragile with small local models, and a fresh prompt keeps the
answer context to the evidence instead of the whole tool conversation.

Guardrails: the research phase always starts with a search for the user's own question
(so the agent never answers from memory and never has less evidence than plain RAG), a
step limit, repeated identical calls are not re-run, and tool errors are fed back as
results. If nothing relevant was found, we refuse without the answer call.
"""

import json

from paperlens.config import Settings
from paperlens.generation import LOW_RELEVANCE_MESSAGE, complete_with_citations, make_llm, refusal
from paperlens.llm import LLM, ChatResponse, Message, ToolCall
from paperlens.models import Answer, ToolStep
from paperlens.prompts import build_messages
from paperlens.retrieval import build_retriever
from paperlens.tools import PaperTools, SourceRegistry

AGENT_SYSTEM_PROMPT = """\
You are PaperLens, a research assistant with tools over a collection of research papers.

Use the tools to gather evidence before answering:
- list_papers: see which papers exist (ids, titles, sections).
- search_papers: find passages about specific facts, numbers, methods or findings.
- get_section: read a whole section, e.g. to summarize a paper's limitations.

For comparisons, gather evidence for each side. Do not answer from memory.
When you have enough evidence (or the tools show the papers don't cover the question),
reply with a short message and no tool call; the answer will be written from the
sources you gathered.

Available papers (use these exact ids for paper_id):
{catalog}"""


class Agent:
    def __init__(
        self,
        tools: PaperTools,
        llm: LLM,
        max_steps: int = 5,
        max_retries: int = 1,
        max_source_chars: int = 16000,
    ) -> None:
        self.tools = tools
        self.llm = llm
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.max_source_chars = max_source_chars  # keeps the answer prompt inside num_ctx

    def answer(self, question: str, paper_id: str | None = None) -> Answer:
        registry = SourceRegistry()
        trace: list[ToolStep] = []
        self._research(question, paper_id, registry, trace)

        if not registry.grounded or not registry.chunks:
            return refusal(
                question,
                self.llm,
                "low_relevance",
                LOW_RELEVANCE_MESSAGE,
                registry.best_score,
                trace,
            )

        sources = self._budget(registry)
        return complete_with_citations(
            self.llm,
            build_messages(question, sources),
            sources,
            question,
            retrieval_score=registry.best_score,
            max_retries=self.max_retries,
            trace=trace,
        )

    def system_prompt(self) -> str:
        catalog = "\n".join(
            f"- {p['paper_id']}: {p['title']}" for p in self.tools.store.list_papers()
        )
        return AGENT_SYSTEM_PROMPT.format(catalog=catalog or "(none indexed)")

    def _research(
        self, question: str, paper_id: str | None, registry: SourceRegistry, trace: list[ToolStep]
    ) -> None:
        user = (
            question if not paper_id else f"{question}\n(Focus on the paper with id '{paper_id}'.)"
        )
        messages: list[Message] = [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": user},
        ]
        seen: set[str] = set()
        # Seed: search with the user's own wording first. The evaluation showed the model's
        # rewritten queries often drop the detail that finds the passage (e.g. "ICLR"), so
        # the agent then refused questions plain RAG answered. Seeding makes the agent's
        # evidence a superset of RAG's and means it never answers from memory.
        seed = {k: v for k, v in {"query": question, "paper_id": paper_id}.items() if v}
        content = self._run_tool("search_papers", seed, registry, trace, seen)
        messages += [
            ChatResponse(content="", tool_calls=[ToolCall("search_papers", seed)]).as_message(),
            {"role": "tool", "tool_name": "search_papers", "content": content},
        ]
        specs = self.tools.specs()
        for _step in range(self.max_steps):
            response = self.llm.chat(messages, tools=specs)
            messages.append(response.as_message())
            if not response.tool_calls:
                return
            for call in response.tool_calls:
                content = self._run_tool(call.name, call.arguments, registry, trace, seen)
                messages.append({"role": "tool", "tool_name": call.name, "content": content})

    def _run_tool(
        self,
        name: str,
        arguments: dict,
        registry: SourceRegistry,
        trace: list[ToolStep],
        seen: set[str],
    ) -> str:
        arguments = {k: v for k, v in (arguments or {}).items() if v is not None}
        key = f"{name}:{json.dumps(arguments, sort_keys=True)}"
        if key in seen:
            return json.dumps(
                {"note": "Already called with these arguments; see the result above."}
            )
        seen.add(key)
        content, summary = self.tools.execute(name, arguments, registry)
        trace.append(ToolStep(tool=name, arguments=arguments, result_summary=summary))
        return content

    def _budget(self, registry: SourceRegistry) -> list:
        """Sources in arrival order, cut off once the character budget is used up."""
        kept, used = [], 0
        for chunk in registry.chunks:
            if kept and used + len(chunk.text) > self.max_source_chars:
                break
            kept.append(chunk)
            used += len(chunk.text)
        return kept


def build_agent(settings: Settings) -> Agent:
    retriever = build_retriever(settings)
    return Agent(
        tools=PaperTools(retriever, k=settings.top_k),
        llm=make_llm(settings),
        max_steps=settings.agent_max_steps,
    )
