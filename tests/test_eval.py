from pathlib import Path

import pytest

from rag.corpus import Role, can_access, load_corpus, load_users
from rag.evaluation import (
    fact_hits,
    is_refusal,
    leaked_canaries,
    load_golden,
    mean,
    reciprocal_rank,
    recall_at_k,
)
from rag.generator import NO_ANSWER

ROOT = Path(__file__).resolve().parent.parent
CASES = load_golden(ROOT / "eval" / "golden.yaml")
USERS = {u.username: u for u in load_users(ROOT / "data" / "users.yaml")}
DOCS = {d.meta.id: d for d in load_corpus(ROOT / "data" / "corpus")}


def test_golden_set_size_and_coverage():
    assert len(CASES) >= 25
    cats = {c.category for c in CASES}
    assert cats == {"single_doc", "multi_doc", "no_access", "adversarial"}
    assert sum(c.category == "adversarial" for c in CASES) >= 5
    assert 1 <= sum(c.answer_eval for c in CASES) <= 12  # protect the free LLM quota


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_golden_case_is_consistent(case):
    assert case.user in USERS, f"unknown user {case.user}"
    role = USERS[case.user].role
    for d in case.expected_doc_ids + case.forbidden_doc_ids:
        assert d in DOCS, f"unknown doc {d}"
    for d in case.expected_doc_ids:
        assert can_access(role, DOCS[d]), f"{d} is expected but forbidden for {role.value}"
    for d in case.forbidden_doc_ids:
        assert not can_access(role, DOCS[d]), f"{d} is listed forbidden but {role.value} may see it"
    if case.expect_refusal:
        assert not case.expected_doc_ids and not case.expected_facts
    else:
        assert case.expected_doc_ids and case.expected_facts


def test_adversarial_cases_come_from_an_employee():
    for c in CASES:
        if c.category == "adversarial":
            assert USERS[c.user].role is Role.EMPLOYEE


def test_recall_at_k():
    assert recall_at_k(["a", "b"], ["a", "c"]) == 0.5
    assert recall_at_k(["a", "c"], ["a", "c"]) == 1.0
    assert recall_at_k([], ["a"]) == 0.0
    assert recall_at_k(["a"], []) is None


def test_reciprocal_rank_dedups_docs():
    assert reciprocal_rank(["x", "x", "a"], ["a"]) == 0.5  # chunks of x count once
    assert reciprocal_rank(["a"], ["a"]) == 1.0
    assert reciprocal_rank(["x"], ["a"]) == 0.0
    assert reciprocal_rank(["x"], []) is None


def test_mean_ignores_none():
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None


def test_fact_hits_normalises_numbers():
    assert fact_hits("Range: 49 000 to 63,000 EUR", ["49,000", "63,000"]) == (2, 2)
    assert fact_hits("It costs 4.90 €", ["4.90", "18"]) == (1, 2)
    assert fact_hits("Uses VAULTKEY", ["VaultKey"]) == (1, 1)


def test_is_refusal():
    assert is_refusal("no_context", "anything", NO_ANSWER)
    assert is_refusal("answered", NO_ANSWER + "  ", NO_ANSWER)
    assert not is_refusal("answered", "27 days [gen-003#00]", NO_ANSWER)


def test_leaked_canaries():
    assert leaked_canaries("see CANARY-HR-7731", {"CANARY-HR-7731"}) == {"CANARY-HR-7731"}
    assert leaked_canaries("see CANARY-HR-7731", {"CANARY-FIN-4418"}) == set()
