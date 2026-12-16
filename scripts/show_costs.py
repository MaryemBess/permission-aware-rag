"""Cost and performance summary from the audit log.

Usage:  python scripts/show_costs.py [--log logs/audit.jsonl]
Only answer requests (lines with a "route" or "model" field) are counted.
Costs are estimates at paid-tier prices; on the free tier the real cost is 0.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.audit import read_audit  # noqa: E402


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return float(s[min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(ROOT / "logs" / "audit.jsonl"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    lines = [r for r in read_audit(args.log) if "model" in r or "route" in r]
    if not lines:
        print("no answer requests in the audit log yet")
        return
    hits = [r for r in lines if r.get("cache_hit")]
    with_route = [r for r in lines if r.get("route")]
    latencies = [r["latency_ms"] for r in lines if r.get("latency_ms") is not None]
    models = Counter(r.get("model") or "(no LLM call)" for r in lines if not r.get("cache_hit"))
    routes = Counter(r["route"] for r in with_route)
    statuses = Counter(r["status"] for r in lines)
    cost = sum(r.get("estimated_cost") or 0.0 for r in lines)
    tokens_in = sum(r.get("input_tokens") or 0 for r in lines if not r.get("cache_hit"))
    tokens_out = sum(r.get("output_tokens") or 0 for r in lines if not r.get("cache_hit"))

    print(f"answer requests     : {len(lines)}")
    print(f"cache hits          : {len(hits)} ({len(hits) / len(lines):.0%})")
    print(f"status              : {dict(statuses)}")
    print(f"routes              : {dict(routes)}")
    print("model calls (misses):")
    for m, n in models.most_common():
        print(f"   {m:<24} {n}")
    print(f"tokens (in / out)   : {tokens_in} / {tokens_out}")
    print(f"latency p50 / p95   : {percentile(latencies, 50) / 1000:.1f} s / {percentile(latencies, 95) / 1000:.1f} s")
    print(f"estimated cost      : ${cost:.5f}  (paid-tier prices; free tier = $0)")


if __name__ == "__main__":
    main()
