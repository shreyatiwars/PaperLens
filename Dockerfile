# PaperLens API image.
#   docker build -t paperlens .
# The LLM runs in a separate Ollama container (see docker-compose.yml).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    PAPERLENS_PAPERS_DIR=/app/data/papers \
    PAPERLENS_CHROMA_DIR=/app/data/chroma

WORKDIR /app

# CPU-only PyTorch: the default wheel bundles CUDA libraries (~2 GB) we don't use.
# Installed first, in its own layer, so code changes don't re-download it.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies next (cached unless pyproject.toml changes), then the source.
COPY pyproject.toml README.md ./
COPY src/paperlens/__init__.py src/paperlens/__init__.py
RUN pip install . && pip uninstall -y paperlens
COPY src ./src
RUN pip install --no-deps .

# Bake the embedding and reranker models into the image: the container starts
# without downloading anything and works offline.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Run as an unprivileged user; papers and the index live on a mounted volume.
RUN useradd --create-home --uid 1000 paperlens \
    && mkdir -p /app/data/papers /app/data/chroma \
    && chown -R paperlens /app/data
USER paperlens

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "paperlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
