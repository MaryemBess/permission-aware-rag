"""Permission-aware retrieval: filter by role FIRST, then rank.

The order matters. A post-filter ("rank everything, then drop what the user
may not see") still computes scores for forbidden chunks, and any bug or later
change in the drop step leaks them. Here forbidden chunks are removed before
the similarity is computed, so they are never scored, sorted or returned.

A final guard re-checks every returned chunk anyway (defense in depth) and
raises AccessViolation if anything slipped through.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag.audit import DEFAULT_AUDIT_PATH, new_request_id, write_audit
from rag.corpus import Role, User, can_access, load_users
from rag.index import DEFAULT_INDEX_DIR, Index, SearchResult, load_index

DEFAULT_USERS_PATH = Path("data/users.yaml")
DEFAULT_MIN_SCORE = 0.2


class UnknownUserError(LookupError):
    """The user is not in users.yaml: deny by default."""


class AccessViolation(RuntimeError):
    """A chunk the user may not see reached the output. Must never happen."""


@dataclass
class RetrievalResponse:
    request_id: str
    user: User
    results: list[SearchResult]
    hidden_count: int  # chunks removed by the access filter
    query_vector: np.ndarray | None = None  # reused by the semantic cache


def allowed_mask(index: Index, role: Role) -> np.ndarray:
    """Boolean array: True where the role may see the chunk."""
    return np.array([can_access(role, c) for c in index.chunks], dtype=bool)


class Retriever:
    def __init__(
        self,
        index: Index,
        users: list[User],
        audit_path: str | Path = DEFAULT_AUDIT_PATH,
    ):
        self.index = index
        self.audit_path = Path(audit_path)
        self._users: dict[str, User] = {}
        for u in users:
            self._users[u.id] = u
            self._users[u.username] = u

    @classmethod
    def from_files(
        cls,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        users_path: str | Path = DEFAULT_USERS_PATH,
        audit_path: str | Path = DEFAULT_AUDIT_PATH,
    ) -> Retriever:
        return cls(load_index(index_dir), load_users(users_path), audit_path)

    def resolve_user(self, user: str) -> User:
        found = self._users.get(user.strip().lower()) or self._users.get(user.strip())
        if found is None:
            raise UnknownUserError(f"unknown user '{user}': access denied")
        return found

    def retrieve(
        self,
        user: str,
        query: str,
        k: int = 5,
        min_score: float = DEFAULT_MIN_SCORE,
        audit: bool = True,
    ) -> RetrievalResponse:
        """Retrieve for ``user``. With audit=False the caller (the answer
        pipeline) writes one combined audit line itself; denials are always logged.
        """
        request_id = new_request_id()
        try:
            u = self.resolve_user(user)
        except UnknownUserError:
            write_audit(
                self.audit_path, request_id=request_id, user_id=user, role=None,
                query=query, status="denied",
            )
            raise

        # 1. Pre-filter: keep only rows this role may see.
        mask = allowed_mask(self.index, u.role)
        allowed_rows = np.flatnonzero(mask)
        hidden_count = int(len(mask) - len(allowed_rows))

        # 2. Score ONLY the allowed rows.
        results: list[SearchResult] = []
        q = None
        if len(allowed_rows) and k > 0:
            q = self.index.embed_query(query)
            scores = self.index.embeddings[allowed_rows] @ q
            order = np.argsort(-scores)[:k]
            results = [
                SearchResult(float(scores[i]), self.index.chunks[allowed_rows[i]])
                for i in order
                if scores[i] >= min_score
            ]

        # 3. Defense in depth: re-check every chunk before it leaves this function.
        for r in results:
            if not can_access(u.role, r.chunk):
                raise AccessViolation(
                    f"request {request_id}: chunk {r.chunk.chunk_id} is not allowed for role {u.role.value}"
                )

        if audit:
            write_audit(
                self.audit_path,
                request_id=request_id,
                user_id=u.id,
                role=u.role.value,
                query=query,
                status="ok",
                results=[(r.chunk.chunk_id, r.score) for r in results],
                hidden_count=hidden_count,
            )
        return RetrievalResponse(request_id, u, results, hidden_count, q)


def retrieve(user: str, query: str, k: int = 5, min_score: float = DEFAULT_MIN_SCORE) -> RetrievalResponse:
    """Convenience wrapper using the default index, users file and audit log."""
    return Retriever.from_files().retrieve(user, query, k=k, min_score=min_score)
