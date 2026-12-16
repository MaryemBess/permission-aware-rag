"""Test helpers: a tiny deterministic embedder so fast tests never load a model."""

import re
import zlib
from pathlib import Path

import numpy as np

from rag.chunking import chunk_corpus
from rag.corpus import load_corpus
from rag.index import Index

ROOT = Path(__file__).resolve().parent.parent
STOPWORDS = set(
    "a an and are at by did do does for from get how i in is it much of on or the to "
    "was what when which who with".split()
)


def fake_embedder(texts: list[str], dim: int = 512) -> np.ndarray:
    """Deterministic bag-of-words hashing embedder: no model download, runs in ms."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token in STOPWORDS:
                continue
            out[row, zlib.crc32(token.encode()) % dim] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


def build_fake_index() -> Index:
    chunks = chunk_corpus(load_corpus(ROOT / "data" / "corpus"))
    vectors = fake_embedder([c.embedding_text() for c in chunks])
    return Index(vectors, chunks, {"model": "fake"}, fake_embedder)
