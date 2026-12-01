# PaperLens

Ask questions about a folder of research-paper PDFs and get answers that are **grounded in
the papers**, with **chunk-level citations**, returned as **structured JSON**. Questions
the papers can't answer are **refused** instead of improvised.

- Retrieval-augmented generation (RAG) written in plain Python, no LangChain
- Hybrid retrieval: dense embeddings + BM25 merged with Reciprocal Rank Fusion, optional
  cross-encoder reranking
- Every citation is validated against the retrieved sources; uncited claims are rejected
- A tool-calling agent (`list_papers`, `search_papers`, `get_section`) for questions one
  search can't answer
- FastAPI service, Docker Compose stack with Ollama, and an evaluation suite with measured
  results (below)

Stack: Python 3.11 · FastAPI · Pydantic · PyMuPDF · sentence-transformers · Chroma ·
Ollama (llama3.1:8b) · pytest · Docker

## Example

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How many good comments per paper did MARG-S generate, compared to the baselines?"}'
```

```json
{
  "question": "How many good comments per paper did MARG-S generate, compared to the baselines?",
  "answerable": true,
  "answer": "MARG-S generated 3.7 good comments per paper, compared to 1.7 good comments for the baseline with a single agent and 0.3 good comments for the baseline by Liang et al. (2023) [S2].",
  "citations": [
    {
      "marker": "S2",
      "chunk_id": "marg-multi-agent-review-generation::c0006",
      "paper_id": "marg-multi-agent-review-generation",
      "paper_title": "MARG: Multi-Agent Review Generation for Scientific Papers",
      "section": "1 Introduction",
      "page_start": 1,
      "page_end": 2,
      "snippet": "We additionally find that by including aspect-specific \"expert\" GPT agents ..."
    }
  ],
  "refusal_reason": null,
  "retrieval_score": 0.74,
  "model": "llama3.1:8b",
  "trace": []
}
```

An off-topic question (`"What is the capital of Australia?"`) returns `"answerable": false`
with `"refusal_reason": "low_relevance"` — without ever calling the LLM.

## How it works

```mermaid
flowchart LR
    PDF[PDFs] --> I[Ingest<br/>PyMuPDF, font-aware<br/>section detection]
    I --> C[Chunk<br/>sentence packing,<br/>per section, overlap]
    C --> E[Embed<br/>MiniLM + title/section header]
    E --> V[(Chroma)]
    Q[Question] --> R{Retrieve<br/>dense + BM25 → RRF<br/>± cross-encoder}
    V --> R
    R -->|top-1 cosine < 0.4| X[Refuse: low_relevance]
    R --> G[Generate<br/>numbered sources,<br/>JSON schema]
    G --> VAL{Validate citations}
    VAL -->|invalid / uncited| G
    VAL --> A[Answer + citations]
    Q -. agent mode .-> T[Tool loop<br/>list_papers / search_papers / get_section]
    T --> G
```

| Stage | Module | What happens |
|---|---|---|
| Ingestion | [`ingest.py`](src/paperlens/ingest.py) | PyMuPDF text blocks per page; headings detected by text pattern **and** font (bold / larger than body text); ligatures, hyphenation and page-number noise cleaned |
| Chunking | [`chunking.py`](src/paperlens/chunking.py) | Sentences packed into ≤800-char chunks with 150-char overlap; chunks never cross sections; References excluded; deterministic ids |
| Indexing | [`embeddings.py`](src/paperlens/embeddings.py), [`store.py`](src/paperlens/store.py), [`index.py`](src/paperlens/index.py) | `all-MiniLM-L6-v2` embeddings of `title \| section` + chunk; one Chroma collection per (model, chunk size); incremental by file hash |
| Retrieval | [`bm25.py`](src/paperlens/bm25.py), [`retrieval.py`](src/paperlens/retrieval.py) | Dense + BM25 (plain Python) fused with RRF; optional cross-encoder rerank; relevance gate on top-1 cosine |
| Generation | [`prompts.py`](src/paperlens/prompts.py), [`generation.py`](src/paperlens/generation.py), [`llm.py`](src/paperlens/llm.py) | Sources as `[S1]..[Sn]`; Ollama JSON-schema output; citations parsed, checked (exist? every claim cited?), one corrective retry, else refusal |
| Agent | [`tools.py`](src/paperlens/tools.py), [`agent.py`](src/paperlens/agent.py) | Research phase with native tool calls, then the same validated answer step over all gathered sources |
| Serving | [`api.py`](src/paperlens/api.py), [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml) | `/ask`, `/search`, `/papers`, `/health`; models loaded once at startup |
| Evaluation | [`evaluation.py`](src/paperlens/evaluation.py), [`eval/questions.jsonl`](eval/questions.jsonl) | Retrieval hit rate@k / MRR, chunk-size comparison, refusal correctness, citation accuracy, LLM-judged faithfulness |

## Design decisions

**Heading detection uses font *and* text.** Testing on real arXiv PDFs showed that text
patterns alone mistake numbered list items and figure labels for headings, and miss
headings that PyMuPDF splits into `"1"` + `"Introduction"`. Requiring a heading font (bold
or larger than the body text, measured per document) fixed both. Sections feed citations
and the `get_section` tool.

**Chunks are sized in characters, measured against tokens.** MiniLM truncates input at
256 word-pieces, silently. 800 characters ≈ 200 tokens leaves headroom; the indexer
counts chunks that still exceed the limit (8 of 788 on the sample papers) instead of
assuming none do.

**Hybrid retrieval with rank fusion.** Dense embeddings capture meaning but blur exact
tokens — numbers, acronyms, model names — which is precisely what factual questions
about papers hinge on. BM25 covers that. RRF merges the two lists by rank, so a BM25
score of 14 never has to be compared with a cosine of 0.6.

**Two layers of refusal.** A similarity threshold (calibrated on the data: in-scope
questions scored 0.55–0.72, off-topic 0.08–0.21) refuses off-topic questions before the
LLM runs. On-topic questions the papers don't answer pass that gate, so the prompt also
lets the model declare `answerable: false`.

**Citations are verified, not trusted.** The model cites short markers (`[S3]`), which a
small model reproduces reliably and the code can check: a marker outside the source
list, an answer without citations, or a factual sentence without a marker triggers one
corrective retry, and a second failure becomes a refusal.

**The agent researches, then answers in a fresh prompt.** Mixing tool calls and
structured output in one call is fragile with a local 8B model. The agent gathers
sources through tools (each chunk gets a global `[S#]`), then the same validated
generation step writes the answer. Real runs showed llama3.1 inventing paper ids, so the
system prompt lists the ids, tools resolve approximate names, and a fallback search runs
whenever the tool phase produced nothing.

**Everything is testable offline.** The LLM, embedder and reranker sit behind small
protocols. Tests use a scripted LLM, a hashing embedder and the real HTTP layer
(`TestClient`); tests that load real models are marked `slow`.

## Evaluation

Run with `paperlens eval --agent --chunk-sizes 400,800,1200`; the full report is in
[`eval/report.md`](eval/report.md). 27 hand-written questions over the three sample
papers: 19 answerable (each labelled with a verbatim quote, so the gold passage can be
found at any chunk size), 4 on-topic but unanswerable, 4 off-topic.

**Retrieval** (19 answerable questions; hit@k = the passage stating the fact is in the top k):

| mode | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| dense only | 37% | 47% | 53% | 0.46 |
| BM25 only | 47% | 79% | 84% | 0.65 |
| hybrid (RRF) | 42% | 68% | 74% | 0.58 |
| **hybrid + cross-encoder rerank** (default) | **74%** | **84%** | **89%** | **0.79** |

Dense retrieval alone misses half the facts: these questions hinge on numbers and names
("3.7 good comments", "39.23%"), exactly where embeddings are weakest. On this question
set BM25 even beats the hybrid; the cross-encoder, which reads question and passage
together, gives the largest gain and is why reranking is on by default.

**Chunk size** (hybrid, no rerank):

| chars | chunks | over 256 tokens | hit@1 | hit@5 | MRR |
|---|---|---|---|---|---|
| 400 | 1587 | 0 | 26% | 68% | 0.47 |
| **800** (default) | 788 | 8 | **42%** | 74% | **0.58** |
| 1200 | 540 | 193 | 42% | 84% | 0.56 |

400-char chunks split facts from their context. 1200 finds more within the top 5
(each hit carries more text) but 36% of its chunks exceed the embedding model's
256-token input, so their tails are invisible to dense search.

**Generation** (llama3.1:8b, reranking on):

| | RAG | agent |
|---|---|---|
| unanswerable questions refused | 100% | 100% |
| off-topic questions refused (all by the gate, no LLM call) | 100% | 100% |
| answerable questions wrongly refused | 16% | 16% |
| answer contains the expected facts | 94% | 94% |
| a citation points to the gold passage | 88% | 88% |
| sentences judged supported by their citations (LLM judge) | 70% | 71% |
| seconds per question (4 GB GPU) | 14 | 25 |

**What evaluation changed.** The [baseline run](eval/report-baseline.md) found three
problems that are now fixed: the agent wrongly refused 37% of answerable questions,
because its own search queries dropped key details, so it now always starts from a
search with the user's wording (16%); answers were cut off when the model wrote an
unescaped `"` inside the JSON string; and reranking was off. Remaining failures are
listed in the raw results: one answer still breaks on quoting, one fact sits in a
footnote that retrieval ranks too low, and one answer passes the keyword check while
being wrong — the LLM judge scored it 0, which is why the suite uses both kinds of check.

## Quick start

**Local** (Python 3.11+, [Ollama](https://ollama.com) running):

```bash
python -m venv .venv && .venv\Scripts\activate    # or: source .venv/bin/activate
pip install -e ".[dev]"
ollama pull llama3.1:8b

# put PDFs in data/papers/, then
paperlens index                         # chunk + embed into Chroma (incremental)
paperlens ask "How many good comments per paper did MARG-S generate?"
paperlens ask "Compare how MARG and Liang et al. evaluated feedback quality" --agent
uvicorn paperlens.api:app --port 8000   # API docs at http://localhost:8000/docs
```

**Docker** (API + Ollama):

```bash
docker compose up -d --build                  # first run pulls the LLM (~4.7 GB)
docker compose run --rm api paperlens index   # index ./data/papers
curl localhost:8000/health
```

### CLI

| Command | Purpose |
|---|---|
| `paperlens inspect` | Sections and chunk previews per PDF (check ingestion) |
| `paperlens index [--rebuild]` | Embed chunks into Chroma |
| `paperlens search "…" [--mode dense\|bm25\|hybrid] [--rerank] [--text]` | Retrieval only, with per-signal scores |
| `paperlens ask "…" [--agent] [--json] [--paper ID]` | Cited answer (or refusal) |
| `paperlens eval [--no-llm] [--agent] [--chunk-sizes 400,800,1200]` | Evaluation report |

### Configuration

Environment variables prefixed with `PAPERLENS_` (see [`.env.example`](.env.example)):
chunk size/overlap, embedding model, `TOP_K`, `RETRIEVAL_MODE`, `RERANK`,
`MIN_RELEVANCE`, `LLM_MODEL`, `OLLAMA_URL`, `AGENT_MAX_STEPS`.
`PAPERLENS_EMBEDDING_MODEL=hashing-512` selects an offline bag-of-words embedder.

### Tests

```bash
pytest            # fast suite: no model downloads, no Ollama
pytest -m slow    # also loads the real embedding model and cross-encoder
```

## Limitations and next steps

- **Latency:** on a 4 GB GPU, llama3.1:8b only partly fits in VRAM (~60–90 s per answer;
  the agent makes several calls). A 3B model would fit fully; a hosted API would be faster.
- **Small evaluation set** from three papers; enough to compare configurations, not to
  claim general accuracy. The faithfulness judge is the same model that answers.
- **PDF parsing heuristics:** wrapped two-line headings are truncated, and example text
  quoted inside a paper can produce false sections. Tables and figures are not parsed.
- **Scale:** BM25 is rebuilt in memory and `list_papers` reads all metadata — fine for
  hundreds of papers, not millions.

## Project history

Built step by step — ingestion → embeddings → retrieval → grounded generation → agent →
API & Docker → evaluation — with tests at each step; `git log` shows the progression,
including fixes driven by testing on real papers.
