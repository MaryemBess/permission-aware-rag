"""Search the index as a given user (access rules applied before ranking).

Usage:
    python scripts/search.py "What are the salary bands?" --user ingrid
    python scripts/search.py "What are the salary bands?" --unsafe-no-filter   # demo only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.corpus import load_users  # noqa: E402
from rag.index import load_index  # noqa: E402
from rag.retriever import DEFAULT_MIN_SCORE, Retriever, UnknownUserError  # noqa: E402


def print_results(results) -> None:
    if not results:
        print("(no result above the score threshold)")
        return
    print(f"{'SCORE':<6} {'CHUNK':<13} {'CLASS':<13} {'ALLOWED ROLES':<34} TEXT")
    for r in results:
        c = r.chunk
        roles = ",".join(x.value for x in c.allowed_roles)
        preview = " ".join(c.text.split())[:100]
        print(f"{r.score:<6.3f} {c.chunk_id:<13} {c.classification.value:<13} {roles:<34} {preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--user", help="username or user id from data/users.yaml")
    who.add_argument(
        "--unsafe-no-filter",
        action="store_true",
        help="DEMO ONLY: search the whole index, ignoring access rules",
    )
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    index_dir = ROOT / "data" / "index"
    print(f"Query: {args.query}")

    if args.unsafe_no_filter:
        print("!!! UNSAFE MODE: access rules are NOT applied. Demo/debug only. !!!\n")
        print_results(load_index(index_dir).search(args.query, k=args.k))
        return

    users = load_users(ROOT / "data" / "users.yaml")
    retriever = Retriever(load_index(index_dir), users, ROOT / "logs" / "audit.jsonl")
    try:
        resp = retriever.retrieve(args.user, args.query, k=args.k, min_score=args.min_score)
    except UnknownUserError as exc:
        sys.exit(f"DENIED: {exc}")
    print(f"User : {resp.user.name} ({resp.user.id}), role = {resp.user.role.value}\n")
    print_results(resp.results)
    print(f"\n{resp.hidden_count} chunks hidden by access rules")
    print(f"request_id: {resp.request_id}")


if __name__ == "__main__":
    main()
