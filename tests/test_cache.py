import json
from pathlib import Path

import numpy as np
import pytest
from fakes import build_fake_index, fake_embedder

from rag.cache import SemanticCache, identifier_tokens, index_version, scope_key
from rag.chunking import Chunk
from rag.corpus import Classification, Department, Role, load_users
from rag.costs import estimate_cost
from rag.generator import Generator, LLMResult
from rag.index import SearchResult
from rag.pipeline import Pipeline
from rag.retriever import Retriever
from rag.router import COMPLEX, SIMPLE, route

ROOT = Path(__file__).resolve().parent.parent
USERS = load_users(ROOT / "data" / "users.yaml")
INDEX = build_fake_index()
STRONG, LIGHT = "gemini-3.5-flash", "gemini-3.5-flash-lite"


def vec(text: str) -> np.ndarray:
    return fake_embedder([text])[0]


def allow_all(_cid: str) -> bool:
    return True


# ---------- cache unit tests ----------


@pytest.fixture
def cache(tmp_path):
    return SemanticCache(tmp_path / "c.sqlite", index_version="v1", threshold=0.9)


def store(cache, role, question, citations=("hr-001#00",), answer="A [hr-001#00]"):
    cache.store(role, question, vec(question), answer, "answered", list(citations), "m", 100, 10)


def test_entry_of_one_role_is_invisible_to_another(cache):
    q = "What are the salary bands?"
    store(cache, "hr", q)
    ctx = {"hr-001#00"}
    assert cache.lookup("hr", q, vec(q), allow_all, ctx) is not None
    # Same question, same vector, guards wide open: still no hit for another role.
    assert cache.lookup("employee", q, vec(q), allow_all, ctx) is None
    assert scope_key("hr", "v1") != scope_key("employee", "v1")


def test_paraphrase_hits_within_same_role(cache):
    store(cache, "hr", "What are the salary bands for 2026?")
    hit = cache.lookup("hr", "What are the 2026 salary bands?", vec("What are the 2026 salary bands?"),
                       allow_all, {"hr-001#00"})
    assert hit is not None and hit.similarity >= 0.9


def test_unrelated_question_misses(cache):
    store(cache, "hr", "What are the salary bands?")
    q = "How many holiday days do I get?"
    assert cache.lookup("hr", q, vec(q), allow_all, {"hr-001#00"}) is None


def test_near_miss_l4_vs_l5_is_blocked_by_identifier_guard(tmp_path):
    loose = SemanticCache(tmp_path / "c.sqlite", index_version="v1", threshold=0.7)
    a, b = "What is the salary range for band L4?", "What is the salary range for band L5?"
    store(loose, "hr", a)
    sim = float(vec(a) @ vec(b))
    assert sim >= 0.7, "the embeddings alone WOULD give a (false) hit"
    assert identifier_tokens(a) == {"l4"} and identifier_tokens(b) == {"l5"}
    assert loose.lookup("hr", b, vec(b), allow_all, {"hr-001#00"}) is None
    assert loose.lookup("hr", a, vec(a), allow_all, {"hr-001#00"}) is not None


def test_hit_requires_citations_allowed_and_in_current_context(cache):
    q = "What are the salary bands?"
    store(cache, "hr", q, citations=["hr-001#00"])
    assert cache.lookup("hr", q, vec(q), lambda cid: False, {"hr-001#00"}) is None
    assert cache.lookup("hr", q, vec(q), allow_all, {"gen-003#00"}) is None


def test_index_version_change_invalidates(tmp_path):
    path = tmp_path / "c.sqlite"
    c1 = SemanticCache(path, index_version="v1")
    store(c1, "hr", "What are the salary bands?")
    assert len(SemanticCache(path, index_version="v1")) == 1
    assert len(SemanticCache(path, index_version="v2")) == 0
    assert index_version({"model": "m", "built_at": "t1", "num_chunks": 24}) != index_version(
        {"model": "m", "built_at": "t2", "num_chunks": 24}
    )


def test_ttl_expiry(tmp_path):
    now = [1000.0]
    c = SemanticCache(tmp_path / "c.sqlite", index_version="v1", ttl_seconds=60, clock=lambda: now[0])
    q = "What are the salary bands?"
    store(c, "hr", q)
    assert c.lookup("hr", q, vec(q), allow_all, {"hr-001#00"}) is not None
    now[0] += 61
    assert c.lookup("hr", q, vec(q), allow_all, {"hr-001#00"}) is None


@pytest.mark.slow
def test_real_model_near_miss_needs_the_identifier_guard(tmp_path):
    """With the real embedder, L4 vs L5 is ABOVE the threshold: only the guard prevents a false hit."""
    from rag.embeddings import embed

    a, b = "What is the salary range for band L4?", "What is the salary range for band L5?"
    va, vb = embed([a, b])
    c = SemanticCache(tmp_path / "c.sqlite", index_version="v1")  # default threshold
    assert float(va @ vb) >= c.threshold
    c.store("hr", a, va, "L4: 60,000-78,000 [hr-001#00]", "answered", ["hr-001#00"], "m", 1, 1)
    assert c.lookup("hr", b, vb, allow_all, {"hr-001#00"}) is None


# ---------- router ----------


def _chunk(doc_id: str, i: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{i:02d}", doc_id=doc_id, index=i, title="t", text="x",
        department=Department.GENERAL, classification=Classification.PUBLIC, allowed_roles=(Role.EMPLOYEE,),
    )


@pytest.mark.parametrize(
    ("question", "docs_scores", "expected"),
    [
        ("How many holiday days do I get?", [("gen-003", 0.6), ("gen-001", 0.3)], SIMPLE),
        ("How many holiday days do I get?", [("gen-003", 0.6), ("hr-001", 0.55)], COMPLEX),
        ("How much did the incident cost and what caused it?", [("fin-001", 0.5)], COMPLEX),
        ("Why did the gateway crash?", [("eng-001", 0.5)], COMPLEX),
        ("Compare the L3 and L4 bands", [("hr-001", 0.5)], COMPLEX),
        ("What is the password manager called?", [("gen-004", 0.5), ("gen-004", 0.45)], SIMPLE),
        (" ".join(["word"] * 20) + "?", [("gen-003", 0.5)], COMPLEX),
    ],
)
def test_router(question, docs_scores, expected):
    results = [SearchResult(s, _chunk(d, i)) for i, (d, s) in enumerate(docs_scores)]
    assert route(question, results).name == expected


def test_cost_estimate():
    assert estimate_cost("gemini-3.5-flash", 1_000_000, 0) == pytest.approx(1.50)
    assert estimate_cost("gemini-3.5-flash-lite", 0, 1_000_000) == pytest.approx(2.50)
    assert estimate_cost("unknown", 10, 10) == 0.0


# ---------- pipeline integration ----------


class CountingLLM:
    def __init__(self):
        self.calls = []

    def generate(self, model, system, prompt):
        self.calls.append(model)
        cid = prompt.split("<<<CHUNK id=")[1].split(" ")[0]
        return LLMResult(f"Answer for this role [{cid}].", 200, 20)


def make(tmp_path, llm):
    retriever = Retriever(INDEX, USERS, tmp_path / "audit.jsonl")
    cache = SemanticCache(tmp_path / "c.sqlite", index_version="v1", threshold=0.9)
    return Pipeline(retriever, Generator(llm, STRONG, LIGHT), cache=cache)


def audit_lines(p):
    return [json.loads(x) for x in p.retriever.audit_path.read_text(encoding="utf-8").splitlines()]


def test_repeat_question_hits_cache_and_saves_a_call(tmp_path):
    llm = CountingLLM()
    p = make(tmp_path, llm)
    q = "What are the salary bands?"
    first = p.ask("tomas", q, min_score=0.0)
    second = p.ask("tomas", q, min_score=0.0)
    assert not first.cache_hit and second.cache_hit
    assert len(llm.calls) == 1
    assert second.answer == first.answer and second.estimated_cost == 0.0
    lines = audit_lines(p)
    assert [x["cache_hit"] for x in lines] == [False, True]
    for line in lines:
        assert {"route", "model", "latency_ms", "input_tokens", "output_tokens", "estimated_cost"} <= set(line)
    assert lines[0]["estimated_cost"] > 0 and lines[1]["estimated_cost"] == 0


def test_hr_answer_is_never_served_to_employee(tmp_path):
    llm = CountingLLM()
    p = make(tmp_path, llm)
    q = "What are the salary bands?"
    hr = p.ask("tomas", q, min_score=0.0)
    emp = p.ask("ingrid", q, min_score=0.0)
    assert any(c.startswith("hr-001") for c in hr.citations)
    assert not emp.cache_hit
    assert not any(c.startswith("hr-") for c in emp.citations)
    assert "hr-001" not in emp.answer


def test_routing_uses_light_model_for_simple_and_strong_for_complex(tmp_path):
    llm = CountingLLM()
    p = make(tmp_path, llm)
    simple = p.ask("ingrid", "What is the password manager called?", min_score=0.0)
    complex_ = p.ask("karim", "How much did the August cold-chain incident cost and what caused it?",
                     min_score=0.0)
    assert simple.route == SIMPLE and simple.model == LIGHT
    assert complex_.route == COMPLEX and complex_.model == STRONG
