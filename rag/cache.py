"""Permission-aware semantic cache (SQLite).

Why the cache is partitioned by role
------------------------------------
An answer is built from the chunks the asker was allowed to see. If the cache
were shared across roles, an HR user asking "What are the salary bands?" would
store an answer full of salary figures, and the next employee asking the same
question would get it straight from the cache: the retrieval filter would be
bypassed entirely and confidential data would leak. So:

1. Every entry lives in a SCOPE = hash(role + index version). A lookup only
   ever sees entries of the caller's own scope.
2. On a hit we re-check that every chunk the cached answer cites is allowed
   for the current user (can_access) and is in the context just retrieved for
   this question. Belt and braces: rule 1 already guarantees it.
3. A new index version (re-built corpus, changed permissions) wipes the cache.

Similarity guard: questions that differ only by an identifier ("L4 salary band"
vs "L5 salary band", "Q3" vs "Q4") embed almost identically. A hit therefore
also requires the same "identifier tokens" (anything containing a digit).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_CACHE_PATH = Path("data/cache/semantic_cache.sqlite")
DEFAULT_THRESHOLD = 0.92
DEFAULT_TTL_SECONDS = 7 * 24 * 3600
IDENTIFIER = re.compile(r"\b[\w-]*\d[\w-]*\b")


def scope_key(role: str, index_version: str) -> str:
    return hashlib.sha256(f"{role}|{index_version}".encode()).hexdigest()[:16]


def identifier_tokens(text: str) -> frozenset[str]:
    """Tokens containing a digit, e.g. L4, Q3, FL-101, 2026."""
    return frozenset(t.lower() for t in IDENTIFIER.findall(text))


@dataclass
class CacheEntry:
    question: str
    answer: str
    status: str
    citations: list[str]
    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    created_at: float
    similarity: float = 0.0
    extra: dict = field(default_factory=dict)


class SemanticCache:
    def __init__(
        self,
        path: str | Path = DEFAULT_CACHE_PATH,
        index_version: str = "unknown",
        threshold: float = DEFAULT_THRESHOLD,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
    ):
        self.path = Path(path)
        self.index_version = index_version
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, question TEXT NOT NULL,
                embedding BLOB NOT NULL, answer TEXT NOT NULL, status TEXT NOT NULL,
                citations TEXT NOT NULL, model TEXT, input_tokens INTEGER,
                output_tokens INTEGER, created_at REAL NOT NULL)"""
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS by_scope ON entries(scope)")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        self._invalidate_if_index_changed()

    def _invalidate_if_index_changed(self) -> None:
        row = self.db.execute("SELECT value FROM meta WHERE key='index_version'").fetchone()
        if row is None or row[0] != self.index_version:
            self.db.execute("DELETE FROM entries")
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('index_version', ?)", (self.index_version,))
            self.db.commit()

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM entries").fetchone()[0]

    def lookup(
        self,
        role: str,
        question: str,
        vector: np.ndarray,
        is_allowed: Callable[[str], bool],
        context_ids: set[str],
    ) -> CacheEntry | None:
        """Best entry of this role's scope above the threshold that passes all guards."""
        rows = self.db.execute(
            "SELECT question, embedding, answer, status, citations, model, input_tokens, "
            "output_tokens, created_at FROM entries WHERE scope=? AND created_at>=?",
            (scope_key(role, self.index_version), self.clock() - self.ttl_seconds),
        ).fetchall()
        q_ids = identifier_tokens(question)
        best: CacheEntry | None = None
        for (q, emb, answer, status, cits, model, tin, tout, created) in rows:
            sim = float(np.frombuffer(emb, dtype=np.float32) @ vector.astype(np.float32))
            if sim < self.threshold or (best and sim <= best.similarity):
                continue
            if identifier_tokens(q) != q_ids:
                continue  # near-miss guard: L4 vs L5, Q3 vs Q4 ...
            citations = json.loads(cits)
            if not all(is_allowed(c) and c in context_ids for c in citations):
                continue  # never serve an answer citing something outside this user's context
            best = CacheEntry(q, answer, status, citations, model, tin, tout, created, sim)
        return best

    def store(self, role: str, question: str, vector: np.ndarray, answer: str, status: str,
              citations: list[str], model: str | None, input_tokens: int | None,
              output_tokens: int | None) -> None:
        self.db.execute(
            "INSERT INTO entries (scope, question, embedding, answer, status, citations, model, "
            "input_tokens, output_tokens, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                scope_key(role, self.index_version), question,
                vector.astype(np.float32).tobytes(), answer, status, json.dumps(citations),
                model, input_tokens, output_tokens, self.clock(),
            ),
        )
        self.db.commit()

    def clear(self) -> None:
        self.db.execute("DELETE FROM entries")
        self.db.commit()


def index_version(manifest: dict) -> str:
    """Changes whenever the index is rebuilt (or a different embedding model is used)."""
    return f"{manifest.get('model')}|{manifest.get('built_at')}|{manifest.get('num_chunks')}"
