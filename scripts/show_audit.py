"""Print the last N audit log lines as a table.

Usage:  python scripts/show_audit.py [-n 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.audit import read_audit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=10, help="number of lines (default 10)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    records = read_audit(ROOT / "logs" / "audit.jsonl", last=args.n)
    if not records:
        print("audit log is empty")
        return
    print(
        f"{'TIME (UTC)':<20} {'REQ':<8} {'USER':<6} {'ROLE':<12} {'STATUS':<10} "
        f"{'HIDDEN':>6}  {'QUERY':<42} RETURNED"
    )
    for r in records:
        returned = ", ".join(x["chunk_id"] for x in r["returned"]) or "-"
        query = r["query"] if len(r["query"]) <= 40 else r["query"][:39] + "…"
        print(
            f"{r['timestamp'][:19]:<20} {r['request_id'][:8]:<8} {r['user_id']:<6} "
            f"{r['role'] or '-':<12} {r['status']:<10} {r['hidden_count']:>6}  {query:<42} {returned}"
        )


if __name__ == "__main__":
    main()
