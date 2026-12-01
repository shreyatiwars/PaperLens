"""HTTP API.

    GET  /health   index size and whether the LLM is reachable
    GET  /papers   indexed papers with their sections
    POST /search   retrieval only (debugging / transparency)
    POST /ask      grounded answer with citations; mode "rag" (single-shot) or "agent"

Components (embedding model, Chroma, BM25, LLM client) are built once at startup in the
lifespan hook, so requests don't pay model-loading time. `create_app(components)` lets
tests inject fakes and exercise the real HTTP layer without models or Ollama.

Endpoints are plain `def`: the embedding model and LLM calls block, so FastAPI runs
them in its thread pool instead of blocking the event loop.
"""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from paperlens import __version__
from paperlens.agent import Agent
from paperlens.config import Settings, get_settings
from paperlens.generation import AnswerGenerator, make_llm
from paperlens.llm import LLMError
from paperlens.models import Answer
from paperlens.retrieval import Mode, Retriever, build_retriever
from paperlens.tools import PaperTools


@dataclass
class Components:
    settings: Settings
    retriever: Retriever
    generator: AnswerGenerator
    agent: Agent
    tools: PaperTools


def build_components(settings: Settings) -> Components:
    retriever = build_retriever(settings)
    llm = make_llm(settings)
    tools = PaperTools(retriever, k=settings.top_k)
    retriever.embedder.embed_query("warm-up")  # load the embedding model now, not per request
    return Components(
        settings=settings,
        retriever=retriever,
        generator=AnswerGenerator(retriever, llm, k=settings.top_k, mode=settings.retrieval_mode),
        agent=Agent(tools, llm, max_steps=settings.agent_max_steps),
        tools=tools,
    )


# --- request / response schemas ------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    paper_id: str | None = Field(default=None, description="Restrict to one paper")
    mode: Literal["rag", "agent"] = Field(
        default="rag", description="rag: one retrieval + answer; agent: LLM calls tools"
    )


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=50)
    paper_id: str | None = None
    retrieval_mode: Mode | None = None


class SearchHitOut(BaseModel):
    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page_start: int
    page_end: int
    text: str
    score: float
    dense_score: float | None
    bm25_score: float | None
    rerank_score: float | None


class SearchResponse(BaseModel):
    query: str
    confident: bool
    best_dense_score: float
    hits: list[SearchHitOut]


class PaperOut(BaseModel):
    paper_id: str
    title: str
    num_chunks: int
    sections: list[str]


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    indexed_chunks: int
    llm_model: str
    llm_reachable: bool


# --- app -------------------------------------------------------------------------------


def create_app(components: Components | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.components = components or build_components(get_settings())
        yield

    app = FastAPI(
        title="PaperLens",
        version=__version__,
        description="Question answering over research papers with cited, grounded answers.",
        lifespan=lifespan,
    )

    def comp(request: Request) -> Components:
        return request.app.state.components

    def known_paper(c: Components, paper_id: str | None) -> None:
        if paper_id and paper_id not in {p["paper_id"] for p in c.retriever.store.list_papers()}:
            raise HTTPException(404, f"Unknown paper_id '{paper_id}'")

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        c = comp(request)
        reachable = _ollama_reachable(c.settings.ollama_url)
        chunks = c.retriever.store.count()
        return Health(
            status="ok" if reachable and chunks else "degraded",
            version=__version__,
            indexed_chunks=chunks,
            llm_model=c.settings.llm_model,
            llm_reachable=reachable,
        )

    @app.get("/papers", response_model=list[PaperOut])
    def papers(request: Request) -> list[PaperOut]:
        c = comp(request)
        return [
            PaperOut(**p, sections=c.tools.sections_of(p["paper_id"]))
            for p in c.retriever.store.list_papers()
        ]

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        c = comp(request)
        known_paper(c, body.paper_id)
        result = c.retriever.retrieve(
            body.query,
            k=body.k,
            paper_id=body.paper_id,
            mode=body.retrieval_mode or c.settings.retrieval_mode,
        )
        return SearchResponse(
            query=body.query,
            confident=result.confident,
            best_dense_score=result.best_dense_score,
            hits=[
                SearchHitOut(
                    **h.chunk.model_dump(exclude={"chunk_index"}),
                    score=h.score,
                    dense_score=h.dense_score,
                    bm25_score=h.bm25_score,
                    rerank_score=h.rerank_score,
                )
                for h in result.hits
            ],
        )

    @app.post("/ask", response_model=Answer)
    def ask(body: AskRequest, request: Request) -> Answer:
        c = comp(request)
        known_paper(c, body.paper_id)
        answerer = c.agent if body.mode == "agent" else c.generator
        try:
            return answerer.answer(body.question, paper_id=body.paper_id)
        except LLMError as exc:
            raise HTTPException(503, f"LLM unavailable: {exc}") from exc

    return app


def _ollama_reachable(base_url: str) -> bool:
    try:
        return httpx.get(f"{base_url}/api/tags", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


app = create_app()  # `uvicorn paperlens.api:app`; components load at startup, not import
