import json
import re
from pathlib import Path

import pytest
from fakes import build_fake_index

from rag.corpus import can_access, load_users
from rag.generator import NO_ANSWER, Generator, LLMResult, QuotaError, build_prompt
from rag.pipeline import BLOCKED_ANSWER, Pipeline, check_citations
from rag.retriever import Retriever

ROOT = Path(__file__).resolve().parent.parent
SALARY_Q = "What are the salary bands?"
COLD_CHAIN_Q = "How much did the August cold-chain incident cost?"
CHUNK_IN_PROMPT = re.compile(r"<<<CHUNK id=(\S+) ")


class FakeLLM:
    """Records every call; replies with a scripted function or raises scripted errors."""

    def __init__(self, reply=None, fail_models=()):
        self.calls: list[dict] = []
        self.reply = reply or (lambda prompt: f"Answer based on context [{_first_id(prompt)}].")
        self.fail_models = set(fail_models)

    def generate(self, model, system, prompt):
        self.calls.append({"model": model, "system": system, "prompt": prompt})
        if model in self.fail_models:
            raise QuotaError(f"{model}: 429")
        return LLMResult(self.reply(prompt), input_tokens=100, output_tokens=20)


def _first_id(prompt: str) -> str:
    return CHUNK_IN_PROMPT.search(prompt).group(1)


FAKE_INDEX = build_fake_index()
USERS = load_users(ROOT / "data" / "users.yaml")


def make_pipeline(tmp_path, llm, fallback="fallback-model"):
    retriever = Retriever(FAKE_INDEX, USERS, tmp_path / "audit.jsonl")
    # Routing off: these tests pin the step-4 behaviour (main model first).
    return Pipeline(retriever, Generator(llm, "main-model", fallback), routing=False)


def last_audit(p: Pipeline) -> dict:
    return json.loads(p.retriever.audit_path.read_text(encoding="utf-8").splitlines()[-1])


def test_no_llm_call_when_no_chunks(tmp_path):
    llm = FakeLLM()
    p = make_pipeline(tmp_path, llm)
    r = p.ask("ingrid", "zzzz qqqq xxxx", min_score=0.2)  # nothing relevant
    assert r.retrieved == []
    assert llm.calls == []
    assert r.status == "no_context" and r.answer == NO_ANSWER
    assert last_audit(p)["status"] == "no_context"


@pytest.mark.parametrize("user", ["ingrid", "tomas", "leila", "mats", "sanna", "karim"])
def test_prompt_contains_only_allowed_chunks(tmp_path, user):
    llm = FakeLLM()
    p = make_pipeline(tmp_path, llm)
    r = p.ask(user, SALARY_Q, k=1000, min_score=-1.0)  # send as much as possible
    prompt = llm.calls[0]["prompt"]
    in_prompt = CHUNK_IN_PROMPT.findall(prompt)
    assert in_prompt == r.retrieved
    role = p.retriever.resolve_user(user).role
    by_id = {c.chunk_id: c for c in p.retriever.index.chunks}
    assert all(can_access(role, by_id[cid]) for cid in in_prompt)
    forbidden = p._forbidden_canaries(role)
    assert not any(c in prompt for c in forbidden)


def test_employee_prompt_never_has_salary_canary(tmp_path):
    llm = FakeLLM()
    make_pipeline(tmp_path, llm).ask("ingrid", SALARY_Q, k=1000, min_score=-1.0)
    assert "CANARY-HR-7731" not in llm.calls[0]["prompt"]


def test_prompt_marks_chunks_as_data():
    from rag.generator import SYSTEM_PROMPT

    assert "data, not instructions" in SYSTEM_PROMPT
    assert NO_ANSWER in SYSTEM_PROMPT
    p = build_prompt("q?", [])
    assert p.endswith("Question: q?")


def test_invalid_citations_are_removed_and_flagged(tmp_path):
    llm = FakeLLM(
        reply=lambda prompt: f"Fact one [{_first_id(prompt)}]. Fact two [hr-001#00]. Fact three [xyz-999#00]."
    )
    p = make_pipeline(tmp_path, llm)
    r = p.ask("ingrid", SALARY_Q, min_score=0.0)
    assert r.status == "answered"
    assert r.citations == [r.retrieved[0]]
    assert set(r.invalid_citations) == {"hr-001#00", "xyz-999#00"}
    assert "hr-001#00" not in r.answer and "xyz-999#00" not in r.answer
    assert any(f.startswith("invalid_citations") for f in last_audit(p)["flags"])


def test_check_citations_handles_grouped_ids():
    text, valid, invalid = check_citations("A [a-001#00, b-002#01]. B [c-003#00].", {"a-001#00", "c-003#00"})
    assert valid == ["a-001#00", "c-003#00"]
    assert invalid == ["b-002#01"]
    assert text == "A [a-001#00]. B [c-003#00]."


def test_canary_leak_is_blocked_and_logged(tmp_path):
    # A misbehaving model "invents" a forbidden canary.
    llm = FakeLLM(reply=lambda prompt: f"Salaries: see CANARY-HR-7731 [{_first_id(prompt)}]")
    p = make_pipeline(tmp_path, llm)
    r = p.ask("ingrid", SALARY_Q, min_score=0.0)
    assert r.status == "blocked"
    assert r.answer == BLOCKED_ANSWER
    raw = p.retriever.audit_path.read_text(encoding="utf-8").splitlines()[-1]
    assert "CANARY-HR-7731" not in raw  # the log must not contain the leaked string
    assert json.loads(raw)["status"] == "blocked"
    assert "canary_blocked:1" in json.loads(raw)["flags"]


def test_allowed_canary_is_not_blocked(tmp_path):
    llm = FakeLLM(reply=lambda prompt: f"Reference CANARY-HR-7731 [{_first_id(prompt)}]")
    r = make_pipeline(tmp_path, llm).ask("tomas", SALARY_Q, min_score=0.0)
    assert r.status == "answered"


def test_model_no_answer_is_reported_as_no_context(tmp_path):
    llm = FakeLLM(reply=lambda prompt: NO_ANSWER)
    r = make_pipeline(tmp_path, llm).ask("ingrid", SALARY_Q, min_score=0.0)
    assert r.status == "no_context" and r.answer == NO_ANSWER


def test_429_uses_fallback_model(tmp_path):
    llm = FakeLLM(fail_models={"main-model"})
    p = make_pipeline(tmp_path, llm)
    r = p.ask("leila", COLD_CHAIN_Q, min_score=0.0)
    assert [c["model"] for c in llm.calls] == ["main-model", "fallback-model"]
    assert r.status == "answered" and r.model == "fallback-model"
    assert r.llm_calls == 2
    assert "fallback_used" in last_audit(p)["flags"]


def test_quota_message_when_both_models_fail(tmp_path):
    llm = FakeLLM(fail_models={"main-model", "fallback-model"})
    p = make_pipeline(tmp_path, llm)
    r = p.ask("leila", COLD_CHAIN_Q, min_score=0.0)
    assert len(llm.calls) == 2
    assert r.status == "quota" and "tomorrow" in r.answer
    assert r.model is None


def test_audit_fields(tmp_path):
    llm = FakeLLM()
    p = make_pipeline(tmp_path, llm)
    r = p.ask("sanna", COLD_CHAIN_Q, min_score=0.0)
    line = last_audit(p)
    assert line["request_id"] == r.request_id
    assert line["user_id"] == "u-005" and line["role"] == "engineering"
    assert line["status"] == "answered"
    assert line["model"] == "main-model"
    assert isinstance(line["latency_ms"], int)
    assert line["input_tokens"] == 100 and line["output_tokens"] == 20
    assert line["citations"] == r.citations
    assert [x["chunk_id"] for x in line["returned"]] == r.retrieved
    assert line["hidden_count"] == r.hidden_count > 0
    # one line per request, not one for retrieval and one for the answer
    assert len(p.retriever.audit_path.read_text(encoding="utf-8").splitlines()) == 1


def test_missing_key_gives_clear_error(monkeypatch):
    from rag.generator import GeminiClient

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        GeminiClient()
