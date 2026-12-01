# PaperLens

Ask questions about a folder of research-paper PDFs and get answers grounded in the
papers, with chunk-level citations, returned as structured JSON.

> Work in progress. Built step by step; the Git history shows the progression.

## Roadmap

- [x] Repo setup and configuration
- [x] Ingestion and chunking (PDF -> text -> chunks with metadata)
- [ ] Embeddings and vector store (sentence-transformers + Chroma)
- [ ] Retrieval
- [ ] Grounded generation with citations (Ollama)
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
```
