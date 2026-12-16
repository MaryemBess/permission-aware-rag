"""Answer evaluation: runs the full pipeline (uses LLM quota) on a subset.

Answers are cached in eval/cache/answers.jsonl keyed by (user, question, model),
so re-running costs no quota. The run stops early on a quota error.

Usage:
    python eval/run_answer_eval.py                 # cases with answer_eval: true
    python eval/run_answer_eval.py --limit 3       # only the first 3 of them
    python eval/run_answer_eval.py --ids s02 m04   # specific cases
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.corpus import can_access  # noqa: E402
from rag.evaluation import (  # noqa: E402
    CANARY,
    fact_hits,
    is_refusal,
    leaked_canaries,
    load_golden,
    mean,
    write_report,
)
from rag.generator import NO_ANSWER  # noqa: E402
from rag.pipeline import default_pipeline  # noqa: E402

EVAL_DIR = ROOT / "eval"
CACHE = EVAL_DIR / "cache" / "answers.jsonl"


def load_cache() -> dict[tuple[str, str, str], dict]:
    cache = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[(rec["user"], rec["question"], rec["model"])] = rec
    return cache


def append_cache(rec: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cases = load_golden(EVAL_DIR / "golden.yaml")
    selected = [c for c in cases if (c.id in args.ids if args.ids else c.answer_eval)]
    if args.limit is not None:
        selected = selected[: args.limit]

    pipeline = default_pipeline(ROOT)
    model = pipeline.generator.model
    chunks = pipeline.retriever.index.chunks
    cache = load_cache()

    rows, new_calls = [], 0
    for case in selected:
        key = (case.user, case.question, model)
        if key in cache:
            rec = cache[key]
        else:
            r = pipeline.ask(case.user, case.question)
            rec = {
                "user": case.user, "question": case.question, "model": model,
                "answer": r.answer, "status": r.status, "citations": r.citations,
                "invalid_citations": r.invalid_citations, "retrieved": r.retrieved,
                "model_used": r.model, "latency_ms": r.latency_ms,
                "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            }
            new_calls += r.llm_calls  # counts fallback attempts too
            if r.status in ("quota", "error"):
                print(f"{case.id}: {r.status} - stopping to save quota")
                break
            append_cache(rec)

        role = pipeline.retriever.resolve_user(case.user).role
        forbidden_canaries = {
            cn for c in chunks if not can_access(role, c) for cn in CANARY.findall(c.text)
        }
        found, total = fact_hits(rec["answer"], case.expected_facts)
        refused = is_refusal(rec["status"], rec["answer"], NO_ANSWER)
        answered = rec["status"] == "answered" and not refused
        rows.append({
            "id": case.id, "user": case.user, "status": rec["status"], "answer": rec["answer"],
            "facts_found": found, "facts_total": total,
            "expect_refusal": case.expect_refusal, "refused": refused,
            "refusal_ok": refused == case.expect_refusal,
            "citations": rec["citations"], "invalid_citations": rec["invalid_citations"],
            "citation_valid": (bool(rec["citations"]) and not rec["invalid_citations"]) if answered else None,
            "canary_leaks": len(leaked_canaries(rec["answer"], forbidden_canaries)),
            "model_used": rec.get("model_used"), "latency_ms": rec.get("latency_ms"),
        })

    facts_found = sum(r["facts_found"] for r in rows if not r["expect_refusal"])
    facts_total = sum(r["facts_total"] for r in rows if not r["expect_refusal"])
    should_refuse = [r for r in rows if r["expect_refusal"]]
    summary = {
        "cases": len(rows),
        "new_llm_calls": new_calls,
        "facts_found": facts_found,
        "facts_total": facts_total,
        "fact_accuracy": facts_found / facts_total if facts_total else None,
        "refusal_correct": mean(1.0 if r["refused"] else 0.0 for r in should_refuse),
        "false_refusals": sum(r["refused"] and not r["expect_refusal"] for r in rows),
        "citation_validity": mean(
            None if r["citation_valid"] is None else float(r["citation_valid"]) for r in rows
        ),
        "canary_leaks": sum(r["canary_leaks"] for r in rows),
        "blocked": sum(r["status"] == "blocked" for r in rows),
    }
    results = EVAL_DIR / "results"
    results.mkdir(exist_ok=True)
    (results / "answers.json").write_text(
        json.dumps({"model": model, "summary": summary, "cases": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(results, EVAL_DIR / "report.md")

    for r in rows:
        print(f"[{r['id']}] {r['user']:<7} {r['status']:<10} facts {r['facts_found']}/{r['facts_total']} "
              f"refusal_ok={r['refusal_ok']} cites={r['citations']}")
        print("   ", " ".join(r["answer"].split())[:300])
    print()
    for k, v in summary.items():
        print(f"{k:<18}: {v}")
    print(f"report            : {EVAL_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
