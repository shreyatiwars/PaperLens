# PaperLens

Ask questions about a folder of research-paper PDFs and get answers grounded in the
papers, with chunk-level citations, returned as structured JSON.

> Work in progress. Built step by step; the Git history shows the progression.

## Roadmap

- [x] Repo setup and configuration
- [x] Ingestion and chunking (PDF -> text -> chunks with metadata)
- [x] Embeddings and vector store (sentence-transformers + Chroma)
- [x] Retrieval (hybrid dense + BM25 with RRF, optional cross-encoder rerank, relevance gate)
- [x] Grounded generation with citations (Ollama, JSON-schema output, citation validation, two-layer refusal)
- [ ] Tool-calling agent (`search_papers`, `get_section`, `list_papers`)
- [ ] FastAPI service and Docker
- [ ] Evaluation (hit rate@k, faithfulness, refusal correctness, chunk-size comparison)

## Development

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` elsewhere
pip install -e ".[dev]"
pytest
```

Configuration is read from environment variables prefixed with `PAPERLENS_`
(see `.env.example`).

## Try it

Put some PDFs in `data/papers/`, then:

```bash
paperlens inspect --show 3    # sections found + chunk previews per paper
paperlens index               # embed chunks into Chroma (re-runs skip unchanged PDFs)
paperlens search "Can GPT-4 verify the NeurIPS author checklist?" -k 3 --text
paperlens search "How many good comments did MARG-S generate?" --mode bm25   # or dense / hybrid
paperlens search "..." --rerank   # cross-encoder reranking (downloads ~90 MB once)
paperlens ask "How many good comments per paper did MARG-S generate?"          # needs Ollama
paperlens ask "..." --json        # full structured answer with resolved citations
```

The first `index` downloads the embedding model (~90 MB). Set
`PAPERLENS_EMBEDDING_MODEL=hashing-512` to use an offline bag-of-words baseline instead.

`ask` needs [Ollama](https://ollama.com) running with the configured model
(`ollama pull llama3.1:8b`, or set `PAPERLENS_LLM_MODEL`).

Run the slow tests (they load the real model) with `pytest -m slow`.
