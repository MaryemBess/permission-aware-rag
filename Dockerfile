# Permission-aware RAG API.
#   docker build -t permission-aware-rag .
#   docker run -p 8000:8000 -e GEMINI_API_KEY=... permission-aware-rag
# The Gemini key is passed at RUN time only; it is never copied into the image.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch first: avoids pulling the multi-GB CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY rag/ rag/
COPY api/ api/
COPY scripts/ scripts/
COPY data/corpus/ data/corpus/
COPY data/users.yaml data/users.yaml

# Download the embedding model and build the vector index at build time,
# so the container starts fast and needs no network for retrieval.
RUN python scripts/build_index.py

RUN useradd --create-home appuser && mkdir -p logs && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
