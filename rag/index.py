"""A deliberately simple vector index: a numpy matrix plus a JSON list of chunks.

Embeddings are L2-normalised, so cosine similarity is a plain dot product.
No vector database: the whole retrieval logic fits on one screen.

Files written to ``out_dir``:
    embeddings.npy  float32 matrix, one row per chunk
    chunks.json     chunk metadata + text, same order as the rows
    manifest.json   model name, dimension, counts, build time
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rag.chunking import Chunk, chunk_corpus
from rag.corpus import load_corpus
from rag.embeddings import embed, model_name

DEFAULT_INDEX_DIR = Path("data/index")


@dataclass(frozen=True)
class SearchResult:
    score: float
    chunk: Chunk


@dataclass
class Index:
    embeddings: np.ndarray
    chunks: list[Chunk]
    manifest: dict

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Top-k chunks by cosine similarity. No access filtering (yet)."""
        if not self.chunks:
            return []
        q = embed([query], self.manifest["model"])[0]
        scores = self.embeddings @ q
        k = min(k, len(self.chunks))
        top = np.argsort(-scores)[:k]
        return [SearchResult(float(scores[i]), self.chunks[i]) for i in top]


def build_index(corpus_path: str | Path, out_dir: str | Path = DEFAULT_INDEX_DIR) -> Index:
    docs = load_corpus(corpus_path)
    chunks = chunk_corpus(docs)
    name = model_name()
    vectors = embed([c.embedding_text() for c in chunks], name)

    manifest = {
        "model": name,
        "dim": int(vectors.shape[1]),
        "num_docs": len(docs),
        "num_chunks": len(chunks),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", vectors)
    (out / "chunks.json").write_text(
        json.dumps([c.model_dump(mode="json") for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return Index(vectors, chunks, manifest)


def load_index(index_dir: str | Path = DEFAULT_INDEX_DIR) -> Index:
    d = Path(index_dir)
    if not (d / "manifest.json").exists():
        raise FileNotFoundError(f"no index in {d}; run scripts/build_index.py first")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    chunks = [
        Chunk.model_validate(c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))
    ]
    vectors = np.load(d / "embeddings.npy")
    if len(chunks) != vectors.shape[0]:
        raise ValueError(f"index is corrupt: {len(chunks)} chunks but {vectors.shape[0]} vectors")
    return Index(vectors, chunks, manifest)


def search(query: str, k: int = 5, index_dir: str | Path = DEFAULT_INDEX_DIR) -> list[SearchResult]:
    return load_index(index_dir).search(query, k)
