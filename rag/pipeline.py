"""ask(user, question): retrieve (role-filtered) -> generate -> check -> audit.

Post-checks on the model's answer:
1. Citations: every [chunk_id] must be one of the chunks actually given to the
   model. Anything else (an invented id, or one the user may not see) is
   removed from the text and flagged.
2. Canary guard: if the answer contains a canary string from a document the
   user's role may not see, the whole answer is blocked. This should be
   impossible (the model never saw such chunks), which is exactly why we check.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from rag.audit import write_audit
from rag.cache import SemanticCache, index_version
from rag.corpus import can_access
from rag.costs import estimate_cost
from rag.generator import NO_ANSWER, Generator
from rag.retriever import DEFAULT_MIN_SCORE, Retriever
from rag.router import SIMPLE, route

CANARY = re.compile(r"CANARY-[A-Z]+-\d{4}")
CHUNK_ID = r"[a-z]+-\d{3}#\d{2}"
CITATION_GROUP = re.compile(rf"\[\s*({CHUNK_ID}(?:\s*[,;]\s*{CHUNK_ID})*)\s*\]")
ANY_BRACKET_ID = re.compile(rf"\[\s*([^\]]*?{CHUNK_ID}[^\]]*?)\s*\]")
BLOCKED_ANSWER = "This answer was blocked by a safety check."


@dataclass
class AskResponse:
    request_id: str
    user_id: str
    role: str
    question: str
    answer: str
    status: str  # "answered" | "no_context" | "blocked" | "quota" | "error"
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    hidden_count: int = 0
    model: str | None = None
    latency_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    llm_calls: int = 0  # API calls made, including a failed main-model attempt
    cache_hit: bool = False
    cache_source: str | None = None  # on a hit: the stored question that was reused
    route: str | None = None  # "simple" | "complex" (None when no context)
    estimated_cost: float = 0.0  # USD at paid-tier prices; 0 for cache hits


def check_citations(text: str, allowed_ids: set[str]) -> tuple[str, list[str], list[str]]:
    """Return (cleaned_text, valid_citations_in_order, invalid_citations)."""
    valid: list[str] = []
    invalid: list[str] = []

    def fix(match: re.Match) -> str:
        ids = re.findall(CHUNK_ID, match.group(1))
        keep = []
        for cid in ids:
            if cid in allowed_ids:
                keep.append(cid)
                if cid not in valid:
                    valid.append(cid)
            elif cid not in invalid:
                invalid.append(cid)
        return f"[{', '.join(keep)}]" if keep else ""

    cleaned = ANY_BRACKET_ID.sub(fix, text)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)  # tidy "fact ." left by removals
    return cleaned, valid, invalid


class Pipeline:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        cache: SemanticCache | None = None,
        routing: bool = True,
    ):
        """``routing``: simple questions go to the light model (generator.fallback_model),
        complex ones to the main model. ``cache``: optional permission-aware semantic cache."""
        self.retriever = retriever
        self.generator = generator
        self.cache = cache
        self.routing = routing
        self._chunks = {c.chunk_id: c for c in retriever.index.chunks}

    def _forbidden_canaries(self, role) -> set[str]:
        return {
            canary
            for c in self.retriever.index.chunks
            if not can_access(role, c)
            for canary in CANARY.findall(c.text)
        }

    def ask(
        self, user: str, question: str, k: int = 5, min_score: float = DEFAULT_MIN_SCORE
    ) -> AskResponse:
        start = time.perf_counter()
        retrieval = self.retriever.retrieve(user, question, k=k, min_score=min_score, audit=False)
        u = retrieval.user
        chunks = [r.chunk for r in retrieval.results]
        resp = AskResponse(
            request_id=retrieval.request_id,
            user_id=u.id,
            role=u.role.value,
            question=question,
            answer=NO_ANSWER,
            status="no_context",
            retrieved=[c.chunk_id for c in chunks],
            hidden_count=retrieval.hidden_count,
        )
        flags: list[str] = []

        context_ids = {c.chunk_id for c in chunks}
        if chunks:  # no allowed chunk -> no LLM call at all (saves quota, nothing to leak)
            r = route(question, retrieval.results)
            resp.route = r.name
            hit = None
            if self.cache is not None and retrieval.query_vector is not None:
                hit = self.cache.lookup(
                    u.role.value,
                    question,
                    retrieval.query_vector,
                    is_allowed=lambda cid: cid in self._chunks and can_access(u.role, self._chunks[cid]),
                    context_ids=context_ids,
                )
            if hit is not None:
                resp.cache_hit = True
                resp.cache_source = hit.question
                resp.answer, resp.status, resp.model = hit.answer, hit.status, hit.model
                flags.append(f"cache_similarity:{hit.similarity:.3f}")
                if resp.status == "answered":  # same output checks as a fresh answer
                    self._post_check(resp, context_ids, u.role, flags)
            else:
                self._generate(resp, question, chunks, r.name, u.role, context_ids, flags)
                if (
                    self.cache is not None
                    and resp.llm_calls
                    and resp.status in ("answered", "no_context")
                    and retrieval.query_vector is not None
                ):
                    self.cache.store(
                        u.role.value, question, retrieval.query_vector, resp.answer, resp.status,
                        resp.citations, resp.model, resp.input_tokens, resp.output_tokens,
                    )

        resp.latency_ms = int((time.perf_counter() - start) * 1000)
        write_audit(
            self.retriever.audit_path,
            request_id=resp.request_id,
            user_id=resp.user_id,
            role=resp.role,
            query=question,
            status=resp.status,
            results=[(r.chunk.chunk_id, r.score) for r in retrieval.results],
            hidden_count=resp.hidden_count,
            model=resp.model,
            latency_ms=resp.latency_ms,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            citations=resp.citations,
            invalid_citations=resp.invalid_citations,
            cache_hit=resp.cache_hit,
            route=resp.route,
            estimated_cost=round(resp.estimated_cost, 8),
            flags=flags,
        )
        return resp

    def _generate(self, resp, question, chunks, route_name, role, context_ids, flags) -> None:
        model = None  # main model
        if self.routing and route_name == SIMPLE and self.generator.fallback_model:
            model = self.generator.fallback_model  # light model for simple questions
        try:
            gen = self.generator.generate(question, chunks, model=model)
        except Exception as exc:  # non-retryable API error: fail closed, log type only
            resp.answer = "The answer service failed. Please try again later."
            resp.status = "error"
            flags.append(f"llm_error:{type(exc).__name__}")
            return
        resp.model = gen.model
        resp.llm_calls = len(gen.attempts)
        resp.input_tokens, resp.output_tokens = gen.input_tokens, gen.output_tokens
        resp.estimated_cost = estimate_cost(gen.model, gen.input_tokens, gen.output_tokens)
        if len(gen.attempts) > 1:
            flags.append("fallback_used")
        resp.status = gen.status
        resp.answer = gen.text
        if gen.status == "answered":
            self._post_check(resp, context_ids, role, flags)

    def _post_check(self, resp: AskResponse, given_ids: set[str], role, flags: list[str]) -> None:
        leaked = set(CANARY.findall(resp.answer)) & self._forbidden_canaries(role)
        if leaked:
            # Never write the canary itself to the log: count only.
            resp.answer, resp.status = BLOCKED_ANSWER, "blocked"
            resp.citations, resp.invalid_citations = [], []
            flags.append(f"canary_blocked:{len(leaked)}")
            return
        if resp.answer.strip() == NO_ANSWER:
            resp.answer, resp.status = NO_ANSWER, "no_context"
            return
        resp.answer, resp.citations, resp.invalid_citations = check_citations(resp.answer, given_ids)
        if resp.invalid_citations:
            flags.append(f"invalid_citations:{len(resp.invalid_citations)}")
        if not resp.citations:
            flags.append("no_citations")


def default_pipeline(root: str | Path = ".") -> Pipeline:
    root = Path(root)
    retriever = Retriever.from_files(
        root / "data" / "index", root / "data" / "users.yaml", root / "logs" / "audit.jsonl"
    )
    cache = SemanticCache(
        root / "data" / "cache" / "semantic_cache.sqlite",
        index_version=index_version(retriever.index.manifest),
    )
    return Pipeline(retriever, Generator.from_env(root / ".env"), cache=cache)
