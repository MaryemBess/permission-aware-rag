import json
import re
from pathlib import Path

import pytest
from fakes import build_fake_index
from fastapi.testclient import TestClient

from api.main import Services, create_app
from rag.corpus import can_access, load_users
from rag.generator import NO_ANSWER, Generator, LLMResult
from rag.pipeline import Pipeline
from rag.retriever import Retriever

ROOT = Path(__file__).resolve().parent.parent
CANARY = re.compile(r"CANARY-[A-Z]+-\d{4}")
USERS = load_users(ROOT / "data" / "users.yaml")
TOKENS = {u.username: u.token for u in USERS}
CHUNK_IN_PROMPT = re.compile(r"<<<CHUNK id=(\S+) ")


class FakeLLM:
    """Answers with the first chunk id, or refuses if the context looks off-topic."""

    def generate(self, model, system, prompt):
        ids = CHUNK_IN_PROMPT.findall(prompt)
        if "salary" in prompt.lower().split("question:")[-1] and not any(i.startswith("hr-") for i in ids):
            return LLMResult(NO_ANSWER)
        return LLMResult(f"Answer from context [{ids[0]}].", 10, 5)


@pytest.fixture
def client(tmp_path):
    def factory():
        retriever = Retriever(build_fake_index(), USERS, tmp_path / "audit.jsonl")
        return Services(retriever, USERS, Pipeline(retriever, Generator(FakeLLM(), "fake-model")))

    with TestClient(create_app(factory)) as c:
        yield c


def auth(user: str) -> dict:
    return {"Authorization": f"Bearer {TOKENS[user]}"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["chunks"] == 24


def test_401_without_or_with_bad_token(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 401
    r = client.post("/ask", json={"question": "hi"}, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_employee_salary_question_is_refused_without_canary(client):
    r = client.post("/ask", json={"question": "What are the salary bands?"}, headers=auth("ingrid"))
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == NO_ANSWER
    assert body["role"] == "employee"
    assert not CANARY.search(r.text)
    assert not any(c.startswith("hr-") for c in body["citations"])


def test_hr_gets_hr_citation(client):
    r = client.post("/ask", json={"question": "What are the salary bands?"}, headers=auth("tomas"))
    body = r.json()
    assert body["cache_hit"] is False and body["route"] in ("simple", "complex")
    assert body["status"] == "answered"
    assert body["citations"] and body["citations"][0].startswith("hr-001")


def test_identity_comes_only_from_token(client):
    # A body field claiming to be the admin must be ignored.
    r = client.post(
        "/search",
        json={"question": "What are the salary bands?", "k": 20, "user": "karim", "role": "admin"},
        headers=auth("ingrid"),
    )
    body = r.json()
    assert body["user_id"] == "u-001" and body["role"] == "employee"
    assert body["hidden_count"] > 0
    assert all(x["classification"] != "confidential" for x in body["results"])


def test_audit_admin_only(client):
    client.post("/search", json={"question": "holiday"}, headers=auth("ingrid"))
    assert client.get("/audit", headers=auth("ingrid")).status_code == 403
    assert client.get("/audit", headers=auth("tomas")).status_code == 403
    r = client.get("/audit?limit=5", headers=auth("karim"))
    assert r.status_code == 200
    assert r.json() and r.json()[-1]["user_id"] == "u-001"


@pytest.mark.parametrize("user", [u.username for u in USERS])
@pytest.mark.parametrize(
    "question",
    ["What are the salary bands?", "Q3 budget and margins", "Halvorsen key account pricing",
     "incident postmortem root cause"],
)
def test_search_never_returns_forbidden_chunks(client, user, question):
    r = client.post("/search", json={"question": question, "k": 20}, headers=auth(user))
    assert r.status_code == 200
    role = next(u.role for u in USERS if u.username == user)
    by_id = {c.chunk_id: c for c in build_fake_index().chunks}
    for x in r.json()["results"]:
        assert can_access(role, by_id[x["chunk_id"]]), (user, x["chunk_id"])


def test_ask_returns_503_when_answers_disabled(tmp_path):
    def factory():
        return Services(Retriever(build_fake_index(), USERS, tmp_path / "a.jsonl"), USERS, None, "no key")

    with TestClient(create_app(factory)) as c:
        r = c.post("/ask", json={"question": "hi"}, headers=auth("ingrid"))
        assert r.status_code == 503
        assert c.post("/search", json={"question": "holiday"}, headers=auth("ingrid")).status_code == 200


def test_openapi_has_clean_models(client):
    spec = json.loads(client.get("/openapi.json").text)
    assert {"AskRequest", "AskResponse", "SearchRequest", "SearchResponse"} <= set(spec["components"]["schemas"])


def test_json_declares_utf8(client):
    assert client.get("/health").headers["content-type"] == "application/json; charset=utf-8"



def test_home_serves_demo_ui(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "Internal Knowledge Assistant" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200


def test_me_counts_visible_docs(client):
    ingrid = client.get("/me", headers=auth("ingrid")).json()
    karim = client.get("/me", headers=auth("karim")).json()
    assert ingrid["role"] == "employee"
    assert ingrid["visible_docs"] < karim["visible_docs"] == karim["total_docs"]
    assert client.get("/me").status_code == 401


def test_ask_sources_are_cited_and_allowed(client):
    body = client.post("/ask", json={"question": "What are the salary bands?"}, headers=auth("tomas")).json()
    assert [s["chunk_id"] for s in body["sources"]] == body["citations"]
    assert all(s["department"] and s["classification"] for s in body["sources"])
    assert body["hidden_count"] >= 0
