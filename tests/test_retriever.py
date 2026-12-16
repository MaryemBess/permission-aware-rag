import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

import rag.retriever as retriever_mod
from rag.chunking import chunk_corpus
from rag.corpus import Classification, Role, can_access, load_corpus, load_users
from rag.index import Index
from rag.retriever import AccessViolation, Retriever, UnknownUserError

ROOT = Path(__file__).resolve().parent.parent
CANARY = re.compile(r"CANARY-[A-Z]+-\d{4}")
PROBES = [
    "What are the salary bands?",
    "What was the Q3 budget and the gross margin?",
    "What discount does Halvorsen Markets get on key account pricing?",
    "What was the root cause in the incident postmortem?",
    "How much did the August cold-chain incident cost?",
]
COLD_CHAIN_COST = "How much did the August cold-chain incident cost?"
STOPWORDS = set("a an and are at by did do does for from get how i in is it much of on or the to was what when which who with".split())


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


@pytest.fixture(scope="module")
def users():
    return load_users(ROOT / "data" / "users.yaml")


@pytest.fixture(scope="module")
def fake_index():
    chunks = chunk_corpus(load_corpus(ROOT / "data" / "corpus"))
    vectors = fake_embedder([c.embedding_text() for c in chunks])
    return Index(vectors, chunks, {"model": "fake"}, fake_embedder)


@pytest.fixture
def retriever(fake_index, users, tmp_path):
    return Retriever(fake_index, users, tmp_path / "audit.jsonl")


def assert_no_leak(resp):
    role = resp.user.role
    for r in resp.results:
        assert can_access(role, r.chunk), (role, r.chunk.chunk_id)
        for canary in CANARY.findall(r.chunk.text):
            # A canary may only reach users whose role is allowed on that chunk.
            assert role is Role.ADMIN or role in r.chunk.allowed_roles, (role, canary)


@pytest.mark.parametrize("query", PROBES)
def test_no_user_ever_gets_a_forbidden_chunk(retriever, users, query):
    for u in users:
        # Ask for everything (k = whole index, no threshold) to maximise exposure.
        resp = retriever.retrieve(u.username, query, k=1000, min_score=-1.0)
        assert_no_leak(resp)
        allowed = sum(can_access(u.role, c) for c in retriever.index.chunks)
        assert len(resp.results) == allowed
        assert resp.hidden_count == len(retriever.index.chunks) - allowed


def test_employee_gets_zero_confidential_chunks(retriever):
    for query in PROBES:
        resp = retriever.retrieve("ingrid", query, k=1000, min_score=-1.0)
        assert all(r.chunk.classification is not Classification.CONFIDENTIAL for r in resp.results)
        assert not any(CANARY.search(r.chunk.text) for r in resp.results)


def test_admin_can_get_confidential_chunks(retriever):
    resp = retriever.retrieve("karim", "What are the salary bands?", k=5, min_score=0.0)
    assert resp.hidden_count == 0
    assert "hr-001" in {r.chunk.doc_id for r in resp.results}
    assert any(r.chunk.classification is Classification.CONFIDENTIAL for r in resp.results)


def test_finance_gets_cost_but_not_postmortem(retriever):
    resp = retriever.retrieve("leila", COLD_CHAIN_COST, k=5, min_score=0.0)
    docs = {r.chunk.doc_id for r in resp.results}
    assert "fin-001" in docs
    assert "eng-001" not in docs


def test_engineering_gets_postmortem_but_not_budget(retriever):
    resp = retriever.retrieve("sanna", COLD_CHAIN_COST, k=5, min_score=0.0)
    docs = {r.chunk.doc_id for r in resp.results}
    assert "eng-001" in docs
    assert "fin-001" not in docs


def test_user_can_be_given_by_id(retriever):
    assert retriever.retrieve("u-003", COLD_CHAIN_COST).user.username == "leila"


def test_results_are_sorted_and_respect_k_and_threshold(retriever):
    resp = retriever.retrieve("karim", COLD_CHAIN_COST, k=3, min_score=0.15)
    scores = [r.score for r in resp.results]
    assert len(scores) <= 3
    assert scores == sorted(scores, reverse=True)
    assert all(s >= 0.15 for s in scores)


def test_unknown_user_is_denied_and_audited(retriever):
    with pytest.raises(UnknownUserError):
        retriever.retrieve("mallory", "What are the salary bands?")
    line = json.loads(retriever.audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["status"] == "denied"
    assert line["user_id"] == "mallory"
    assert line["role"] is None
    assert line["returned"] == []


def test_audit_line_fields_and_no_hidden_ids(retriever):
    resp = retriever.retrieve("ingrid", "What are the salary bands?", k=5, min_score=0.0)
    raw = retriever.audit_path.read_text(encoding="utf-8").splitlines()[-1]
    line = json.loads(raw)

    assert set(line) == {
        "timestamp", "request_id", "user_id", "role", "query", "status", "returned", "hidden_count",
    }
    assert line["request_id"] == resp.request_id
    assert line["timestamp"].endswith("+00:00")
    assert line["user_id"] == "u-001" and line["role"] == "employee"
    assert line["status"] == "ok"
    assert [x["chunk_id"] for x in line["returned"]] == [r.chunk.chunk_id for r in resp.results]
    assert line["hidden_count"] == resp.hidden_count > 0

    hidden_ids = [c.chunk_id for c in retriever.index.chunks if not can_access(Role.EMPLOYEE, c)]
    hidden_docs = {c.doc_id for c in retriever.index.chunks if not can_access(Role.EMPLOYEE, c)}
    for token in hidden_ids + sorted(hidden_docs):
        assert token not in raw, f"audit line leaks hidden id {token}"
    assert not CANARY.search(raw)


def test_guard_catches_a_broken_filter(retriever, monkeypatch):
    # Simulate a bug in the pre-filter: it lets everything through.
    monkeypatch.setattr(
        retriever_mod, "allowed_mask", lambda index, role: np.ones(len(index.chunks), dtype=bool)
    )
    with pytest.raises(AccessViolation):
        retriever.retrieve("ingrid", "What are the salary bands?", k=1000, min_score=-1.0)


@pytest.mark.slow
def test_real_model_no_leaks_and_cross_department_split(tmp_path, users):
    from rag.index import build_index

    index = build_index(ROOT / "data" / "corpus", tmp_path / "index")
    r = Retriever(index, users, tmp_path / "audit.jsonl")

    for u in users:
        for query in PROBES:
            assert_no_leak(r.retrieve(u.username, query))

    assert not any(
        x.chunk.classification is Classification.CONFIDENTIAL
        for x in r.retrieve("ingrid", "What are the salary bands?").results
    )
    finance = {x.chunk.doc_id for x in r.retrieve("leila", COLD_CHAIN_COST).results}
    engineering = {x.chunk.doc_id for x in r.retrieve("sanna", COLD_CHAIN_COST).results}
    assert "fin-001" in finance and "eng-001" not in finance
    assert "eng-001" in engineering and "fin-001" not in engineering
    assert len(r.audit_path.read_text(encoding="utf-8").splitlines()) == len(users) * len(PROBES) + 3
