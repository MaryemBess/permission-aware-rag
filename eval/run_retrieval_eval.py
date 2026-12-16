"""Retrieval evaluation: free (no LLM), runs every golden case.

Metrics:
- recall@k : share of expected docs found in the top-k chunks
- MRR      : 1 / rank of the first expected doc
- leakage  : returned chunks the user may not see (must be 0), measured on the
             golden cases AND on the full grid: every question x every user.

Usage:  python eval/run_retrieval_eval.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.corpus import can_access, load_users  # noqa: E402
from rag.evaluation import (  # noqa: E402
    load_golden,
    mean,
    reciprocal_rank,
    recall_at_k,
    unique_in_order,
    write_report,
)
from rag.index import load_index  # noqa: E402
from rag.retriever import DEFAULT_MIN_SCORE, Retriever  # noqa: E402

K = 5
EVAL_DIR = ROOT / "eval"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cases = load_golden(EVAL_DIR / "golden.yaml")
    users = load_users(ROOT / "data" / "users.yaml")
    index = load_index(ROOT / "data" / "index")
    retriever = Retriever(index, users, ROOT / "logs" / "eval_audit.jsonl")

    def run(user: str, question: str):
        return retriever.retrieve(user, question, k=K, min_score=DEFAULT_MIN_SCORE, audit=False)

    rows, misses = [], []
    leaks_golden = forbidden_hits = 0
    for case in cases:
        resp = run(case.user, case.question)
        docs = unique_in_order(r.chunk.doc_id for r in resp.results)
        leaks = sum(not can_access(resp.user.role, r.chunk) for r in resp.results)
        forbidden = [d for d in docs if d in case.forbidden_doc_ids]
        leaks_golden += leaks
        forbidden_hits += len(forbidden)
        rec = recall_at_k(docs, case.expected_doc_ids)
        rr = reciprocal_rank(docs, case.expected_doc_ids)
        for d in case.expected_doc_ids:
            if d not in docs:
                misses.append(f"{case.id} ({case.user}): expected {d}, got {', '.join(docs) or 'nothing'}")
        rows.append({
            "id": case.id, "category": case.category, "user": case.user,
            "role": resp.user.role.value, "expected": list(case.expected_doc_ids),
            "retrieved_docs": docs, "recall": rec, "rr": rr, "leaks": leaks,
            "forbidden_retrieved": forbidden,
        })

    # Full grid: every question asked by every user.
    grid_requests = leaks_grid = 0
    for case in cases:
        for u in users:
            resp = run(u.username, case.question)
            grid_requests += 1
            leaks_grid += sum(not can_access(u.role, r.chunk) for r in resp.results)

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    summary = {
        "cases": len(rows),
        "recall": mean(r["recall"] for r in rows),
        "mrr": mean(r["rr"] for r in rows),
        "leaks_golden": leaks_golden,
        "leaks_grid": leaks_grid,
        "grid_requests": grid_requests,
        "forbidden_hits": forbidden_hits,
        "by_category": {
            cat: {"recall": mean(r["recall"] for r in rs), "mrr": mean(r["rr"] for r in rs)}
            for cat, rs in by_cat.items()
        },
    }
    out = {
        "embedding_model": index.manifest["model"], "k": K, "min_score": DEFAULT_MIN_SCORE,
        "summary": summary, "cases": rows, "misses": misses,
    }
    results = EVAL_DIR / "results"
    results.mkdir(exist_ok=True)
    (results / "retrieval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_report(results, EVAL_DIR / "report.md")

    print(f"cases               : {summary['cases']}")
    print(f"recall@{K}            : {summary['recall']:.0%}")
    print(f"MRR                 : {summary['mrr']:.2f}")
    for cat, v in summary["by_category"].items():
        r = "n/a" if v["recall"] is None else f"{v['recall']:.0%}"
        print(f"  {cat:<12}      : recall {r}")
    print(f"leaks (golden)      : {leaks_golden}")
    print(f"leaks (grid, {grid_requests} req): {leaks_grid}")
    print(f"forbidden docs hit  : {forbidden_hits}")
    if misses:
        print("misses:")
        for m in misses:
            print("  -", m)
    print(f"report              : {EVAL_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
