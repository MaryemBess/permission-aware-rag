"""Free heuristic model router (no LLM call).

simple  -> cheap/fast model: the relevant context comes from ONE document and
           the question is short and single-part.
complex -> stronger model: context from 2+ documents, or a multi-part /
           reasoning question ("... and ...", "why", "compare", ...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.index import SearchResult

SIMPLE, COMPLEX = "simple", "complex"
MAX_SIMPLE_WORDS = 16
# A doc counts as "relevant" if its best chunk is close to the top score.
RELEVANCE_RATIO = 0.75
MULTI_PART = re.compile(
    r"\b(and what|and how|and who|and why|and when|why|compare|comparison|versus|vs\.?|difference|explain)\b"
    r"|\?.+\?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Route:
    name: str  # "simple" | "complex"
    reason: str


def relevant_docs(results: list[SearchResult]) -> list[str]:
    if not results:
        return []
    top = results[0].score
    best: dict[str, float] = {}
    for r in results:
        best[r.chunk.doc_id] = max(best.get(r.chunk.doc_id, -1.0), r.score)
    return [d for d, s in best.items() if s >= top * RELEVANCE_RATIO]


def route(question: str, results: list[SearchResult]) -> Route:
    docs = relevant_docs(results)
    if len(docs) >= 2:
        return Route(COMPLEX, f"context from {len(docs)} documents")
    if MULTI_PART.search(question):
        return Route(COMPLEX, "multi-part or reasoning question")
    if len(question.split()) > MAX_SIMPLE_WORDS:
        return Route(COMPLEX, "long question")
    return Route(SIMPLE, "one document, short single-part question")
