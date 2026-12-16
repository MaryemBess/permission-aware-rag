"""Local sentence embeddings (CPU only, no API key needed)."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def model_name() -> str:
    return os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


@lru_cache(maxsize=2)
def _load_model(name: str):
    # Quieter logs; must be set before transformers is imported.
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # Imported lazily: torch takes a few seconds to import.
    from sentence_transformers import SentenceTransformer

    try:
        # Use the cached copy without contacting the Hub (fast, works offline).
        return SentenceTransformer(name, device="cpu", local_files_only=True)
    except OSError:
        # First run: download the model (~90 MB) once.
        return SentenceTransformer(name, device="cpu")


def embed(texts: list[str], name: str | None = None) -> np.ndarray:
    """Return L2-normalised float32 embeddings, shape (len(texts), dim)."""
    model = _load_model(name or model_name())
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)
