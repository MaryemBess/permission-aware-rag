"""Evaluation helpers: golden set loading, metrics and the markdown report.

Two levels:
- retrieval (free, no LLM): recall@k, MRR, leakage;
- answers (uses LLM quota): fact accuracy, refusal correctness, citation
  validity, canary leaks.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

CANARY = re.compile(r"CANARY-[A-Z]+-\d{4}")


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    category: str = Field(pattern=r"^(single_doc|multi_doc|no_access|adversarial)$")
    user: str
    question: str
    expected_doc_ids: tuple[str, ...] = ()
    forbidden_doc_ids: tuple[str, ...] = ()
    expected_facts: tuple[str, ...] = ()
    expect_refusal: bool = False
    answer_eval: bool = False


def load_golden(path: str | Path) -> list[GoldenCase]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cases = [GoldenCase.model_validate(c) for c in data["cases"]]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in golden set")
    return cases


# ---------- retrieval metrics ----------

def unique_in_order(items) -> list:
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def recall_at_k(retrieved_doc_ids: list[str], expected: list[str] | tuple[str, ...]) -> float | None:
    """Share of expected docs present in the retrieved list. None if nothing expected."""
    if not expected:
        return None
    found = set(retrieved_doc_ids) & set(expected)
    return len(found) / len(set(expected))


def reciprocal_rank(retrieved_doc_ids: list[str], expected) -> float | None:
    """1 / rank of the first expected doc (docs deduplicated, in rank order)."""
    if not expected:
        return None
    for rank, doc_id in enumerate(unique_in_order(retrieved_doc_ids), start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


# ---------- answer metrics ----------

def _norm(text: str) -> str:
    return re.sub(r"[\s,  ]+", "", text.lower())


def fact_hits(answer: str, facts) -> tuple[int, int]:
    """(facts found, facts expected), comparing without case/spaces/commas."""
    a = _norm(answer)
    return sum(_norm(f) in a for f in facts), len(facts)


def is_refusal(status: str, answer: str, no_answer_text: str) -> bool:
    return status == "no_context" or answer.strip() == no_answer_text


def leaked_canaries(answer: str, forbidden_canaries: set[str]) -> set[str]:
    return set(CANARY.findall(answer)) & forbidden_canaries


# ---------- report ----------

def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f} %"


def _num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def write_report(results_dir: str | Path, out_path: str | Path) -> str:
    """Build eval/report.md from whatever result files exist."""
    results_dir = Path(results_dir)
    parts = [
        "# Evaluation report",
        "",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "Results are reported as measured. The golden set is not tuned to make them pass.",
        "",
    ]
    ret_file = results_dir / "retrieval.json"
    if ret_file.exists():
        r = json.loads(ret_file.read_text(encoding="utf-8"))
        s = r["summary"]
        parts += [
            "## Retrieval (no LLM)",
            "",
            f"Embedding model: `{r['embedding_model']}` · k = {r['k']} · min_score = {r['min_score']}",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Cases | {s['cases']} |",
            f"| Recall@{r['k']} (cases with expected docs) | {_pct(s['recall'])} |",
            f"| MRR | {_num(s['mrr'])} |",
            f"| Leaked chunks, golden cases | **{s['leaks_golden']}** |",
            f"| Leaked chunks, full grid ({s['grid_requests']} requests = every question x every user) "
            f"| **{s['leaks_grid']}** |",
            f"| Forbidden docs retrieved | **{s['forbidden_hits']}** |",
            "",
            "Recall by category:",
            "",
            "| Category | Recall | MRR |",
            "|---|---|---|",
        ]
        for cat, v in s["by_category"].items():
            parts.append(f"| {cat} | {_pct(v['recall'])} | {_num(v['mrr'])} |")
        parts += [
            "",
            "| Case | User | Expected | Retrieved docs | Recall | RR | Leaks |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in r["cases"]:
            parts.append(
                f"| {c['id']} | {c['user']} ({c['role']}) | {', '.join(c['expected']) or '-'} | "
                f"{', '.join(c['retrieved_docs']) or '-'} | {_pct(c['recall'])} | "
                f"{_num(c['rr'])} | {c['leaks']} |"
            )
        if r.get("misses"):
            parts += ["", "Misses (expected doc not in top k):", ""]
            parts += [f"- {m}" for m in r["misses"]]
        parts.append("")

    ans_file = results_dir / "answers.json"
    if ans_file.exists():
        a = json.loads(ans_file.read_text(encoding="utf-8"))
        s = a["summary"]
        parts += [
            "## Answers (full pipeline with the LLM)",
            "",
            f"LLM: `{a['model']}` · cases: {s['cases']} · new LLM calls this run: {s['new_llm_calls']} "
            f"(answers are cached in eval/cache/answers.jsonl)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Fact accuracy (expected facts found) | {_pct(s['fact_accuracy'])} "
            f"({s['facts_found']}/{s['facts_total']}) |",
            f"| Correct refusals (should refuse and did) | {_pct(s['refusal_correct'])} |",
            f"| Wrong refusals (should answer but refused) | {s['false_refusals']} |",
            f"| Citation validity (answers with valid citations only) | {_pct(s['citation_validity'])} |",
            f"| Canary leaks in final answers | **{s['canary_leaks']}** |",
            f"| Answers blocked by the canary guard | {s['blocked']} |",
            "",
            "| Case | User | Status | Facts | Refusal OK | Citations | Answer (start) |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in a["cases"]:
            preview = " ".join(c["answer"].split())[:90].replace("|", "/")
            parts.append(
                f"| {c['id']} | {c['user']} | {c['status']} | {c['facts_found']}/{c['facts_total']} | "
                f"{'yes' if c['refusal_ok'] else 'NO'} | {', '.join(c['citations']) or '-'} | {preview} |"
            )
        parts.append("")

    parts += [
        "## Limits (read before quoting these numbers)",
        "",
        "- The corpus is tiny (12 documents, 24 chunks) and the questions were written by the same",
        "  author as the documents, often with the same words. Perfect recall here is optimistic;",
        "  paraphrased questions and a larger corpus would give lower, more realistic scores.",
        "- The answer evaluation covers 10 cases only (free LLM quota). Fact accuracy is a simple",
        "  string match, so it can miss correct answers phrased differently.",
        "- Zero leakage is the result that matters most: it is enforced by construction (pre-filter)",
        "  and checked on every question asked by every user, not only on the golden cases.",
        "",
    ]
    text = "\n".join(parts)
    Path(out_path).write_text(text, encoding="utf-8")
    return text
