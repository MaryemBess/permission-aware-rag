"""Append-only audit log: one JSON line per retrieval request.

What we log, and why:
- who asked (user_id, role) and what they asked (query);
- exactly which chunks they received, with scores: this is what lets us answer
  "did this person ever see document X?" after the fact;
- how many chunks the access filter hid, as a COUNT ONLY.

Why only the count of hidden chunks, never their ids?
The audit log is read by more people than the confidential documents are
(developers, support, security tooling). Listing hidden chunk ids such as
"hr-001#00" next to a query like "salary of Tomas" would itself reveal that a
matching confidential document exists and roughly what it is about. The count
is enough to monitor the filter (e.g. spot a role that suddenly sees
everything) without turning the log into a side channel.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_AUDIT_PATH = Path("logs/audit.jsonl")


def new_request_id() -> str:
    return str(uuid.uuid4())


def write_audit(
    path: str | Path,
    *,
    request_id: str,
    user_id: str,
    role: str | None,
    query: str,
    status: str,
    results: list[tuple[str, float]] = (),
    hidden_count: int = 0,
    **extra,
) -> dict:
    """Append one audit record and return it.

    ``extra`` holds answer-pipeline fields (model, latency_ms, tokens, ...);
    they are added only when given, so retrieval-only lines stay small.
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": request_id,
        "user_id": user_id,
        "role": role,
        "query": query,
        # retrieval: "ok" | "denied"; answers: "answered" | "no_context" | "blocked" | "quota" | "error"
        "status": status,
        "returned": [{"chunk_id": cid, "score": round(score, 4)} for cid, score in results],
        "hidden_count": hidden_count,
        **extra,
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_audit(path: str | Path = DEFAULT_AUDIT_PATH, last: int | None = None) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()
    if last is not None:
        lines = lines[-last:]
    return [json.loads(line) for line in lines if line.strip()]
