"""Grounded answer generation: question -> retrieval -> LLM -> validated, cited Answer.

Refusal happens in two layers:
1. Before the LLM: if retrieval is not confident (top-1 similarity under the
   threshold), refuse immediately -- cheap, and the model never sees irrelevant text.
2. In the LLM: the prompt tells it to set answerable=false when the sources don't
   contain the answer. This catches on-topic questions the papers don't answer.

Every answer's citations are validated. If the model returns invalid JSON, no
citations, or cites a source that doesn't exist, we tell it what was wrong and retry;
if it still fails we return a refusal rather than an unverifiable answer.
`complete_with_citations` implements that loop and is shared with the agent.
"""

from collections.abc import Sequence

from pydantic import ValidationError

from paperlens.config import Settings
from paperlens.llm import LLM, Message, OllamaClient
from paperlens.models import Answer, Chunk, Citation, RefusalReason, ToolStep
from paperlens.prompts import (
    LLMAnswer,
    build_messages,
    citation_problem,
    extract_markers,
    normalize_markers,
)
from paperlens.retrieval import Mode, Retriever, build_retriever

LOW_RELEVANCE_MESSAGE = (
    "I couldn't find anything relevant to this question in the indexed papers, "
    "so I won't answer it."
)
GENERATION_FAILED_MESSAGE = (
    "I couldn't produce an answer with valid citations to the papers, so I won't answer."
)
_BAD_JSON = 'Your reply was not valid JSON of the form {"answerable": ..., "answer": ...}.'


def refusal(
    question: str,
    llm: LLM,
    reason: RefusalReason,
    message: str,
    retrieval_score: float,
    trace: list[ToolStep] | None = None,
) -> Answer:
    return Answer(
        question=question,
        answerable=False,
        answer=message,
        refusal_reason=reason,
        retrieval_score=retrieval_score,
        model=llm.name,
        trace=trace or [],
    )


def complete_with_citations(
    llm: LLM,
    messages: list[Message],
    sources: Sequence[Chunk],
    question: str,
    retrieval_score: float,
    max_retries: int = 1,
    trace: list[ToolStep] | None = None,
) -> Answer:
    """Ask for a JSON answer citing `sources` as [S1]..[Sn]; validate, retry, resolve."""
    schema = LLMAnswer.model_json_schema()
    for _attempt in range(1 + max_retries):
        response = llm.chat(messages, schema=schema)
        try:
            parsed = LLMAnswer.model_validate_json(response.content)
        except ValidationError:
            problem = _BAD_JSON
        else:
            problem = citation_problem(parsed, n_sources=len(sources))
            if problem is None:
                if not parsed.answerable:
                    return refusal(
                        question,
                        llm,
                        "not_in_sources",
                        parsed.answer.strip(),
                        retrieval_score,
                        trace,
                    )
                text = normalize_markers(parsed.answer.strip())
                return Answer(
                    question=question,
                    answerable=True,
                    answer=text,
                    citations=[_citation(n, sources[n - 1]) for n in extract_markers(text)],
                    retrieval_score=retrieval_score,
                    model=llm.name,
                    trace=trace or [],
                )
        messages = [
            *messages,
            response.as_message(),
            {"role": "user", "content": f"{problem} Please answer again."},
        ]
    return refusal(
        question, llm, "generation_failed", GENERATION_FAILED_MESSAGE, retrieval_score, trace
    )


class AnswerGenerator:
    """Single-shot RAG: one retrieval, one (validated) generation."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        k: int = 5,
        mode: Mode = "hybrid",
        max_retries: int = 1,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.mode = mode
        self.max_retries = max_retries

    def answer(self, question: str, paper_id: str | None = None) -> Answer:
        retrieval = self.retriever.retrieve(question, k=self.k, paper_id=paper_id, mode=self.mode)
        score = retrieval.best_dense_score
        if not retrieval.confident or not retrieval.hits:
            return refusal(question, self.llm, "low_relevance", LOW_RELEVANCE_MESSAGE, score)
        chunks = [h.chunk for h in retrieval.hits]
        return complete_with_citations(
            self.llm, build_messages(question, chunks), chunks, question, score, self.max_retries
        )


def _citation(n: int, c: Chunk) -> Citation:
    return Citation(
        marker=f"S{n}",
        chunk_id=c.chunk_id,
        paper_id=c.paper_id,
        paper_title=c.paper_title,
        section=c.section,
        page_start=c.page_start,
        page_end=c.page_end,
        snippet=c.text[:200],
    )


def make_llm(settings: Settings) -> LLM:
    return OllamaClient(settings.llm_model, base_url=settings.ollama_url)


def build_generator(settings: Settings) -> AnswerGenerator:
    return AnswerGenerator(
        retriever=build_retriever(settings),
        llm=make_llm(settings),
        k=settings.top_k,
        mode=settings.retrieval_mode,
    )
