"""Grounded answer generation: question -> retrieval -> LLM -> validated, cited Answer.

Refusal happens in two layers:
1. Before the LLM: if retrieval is not confident (top-1 similarity under the
   threshold), refuse immediately -- cheap, and the model never sees irrelevant text.
2. In the LLM: the prompt tells it to set answerable=false when the sources don't
   contain the answer. This catches on-topic questions the papers don't answer.

Every answer's citations are validated. If the model returns invalid JSON, no
citations, or cites a source that doesn't exist, we tell it what was wrong and retry;
if it still fails we return a refusal rather than an unverifiable answer.
"""

from pydantic import ValidationError

from paperlens.config import Settings
from paperlens.llm import LLM, OllamaClient
from paperlens.models import Answer, Citation, RefusalReason
from paperlens.prompts import (
    LLMAnswer,
    build_messages,
    citation_problem,
    extract_markers,
    normalize_markers,
)
from paperlens.retrieval import Mode, RetrievalResult, RetrievedChunk, Retriever, build_retriever

LOW_RELEVANCE_MESSAGE = (
    "I couldn't find anything relevant to this question in the indexed papers, "
    "so I won't answer it."
)
GENERATION_FAILED_MESSAGE = (
    "I couldn't produce an answer with valid citations to the papers, so I won't answer."
)


class AnswerGenerator:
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
        if not retrieval.confident or not retrieval.hits:
            return self._refusal(question, retrieval, "low_relevance", LOW_RELEVANCE_MESSAGE)
        return self.answer_from_hits(question, retrieval)

    def answer_from_hits(self, question: str, retrieval: RetrievalResult) -> Answer:
        hits = retrieval.hits
        messages = build_messages(question, hits)
        schema = LLMAnswer.model_json_schema()

        for _attempt in range(1 + self.max_retries):
            response = self.llm.chat(messages, schema=schema)
            try:
                parsed = LLMAnswer.model_validate_json(response.content)
            except ValidationError:
                problem = (
                    'Your reply was not valid JSON of the form {"answerable": ..., "answer": ...}.'
                )
            else:
                problem = citation_problem(parsed, n_sources=len(hits))
                if problem is None:
                    return self._build(question, retrieval, parsed)
            messages = [
                *messages,
                response.as_message(),
                {"role": "user", "content": f"{problem} Please answer again."},
            ]
        return self._refusal(question, retrieval, "generation_failed", GENERATION_FAILED_MESSAGE)

    def _build(self, question: str, retrieval: RetrievalResult, parsed: LLMAnswer) -> Answer:
        if not parsed.answerable:
            return self._refusal(question, retrieval, "not_in_sources", parsed.answer.strip())
        text = normalize_markers(parsed.answer.strip())
        citations = [_citation(n, retrieval.hits[n - 1]) for n in extract_markers(text)]
        return Answer(
            question=question,
            answerable=True,
            answer=text,
            citations=citations,
            retrieval_score=retrieval.best_dense_score,
            model=self.llm.name,
        )

    def _refusal(
        self, question: str, retrieval: RetrievalResult, reason: RefusalReason, message: str
    ) -> Answer:
        return Answer(
            question=question,
            answerable=False,
            answer=message,
            refusal_reason=reason,
            retrieval_score=retrieval.best_dense_score,
            model=self.llm.name,
        )


def _citation(n: int, hit: RetrievedChunk) -> Citation:
    c = hit.chunk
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
