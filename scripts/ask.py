"""Ask a question as a given user and get a cited answer from Gemini.

Usage:  python scripts/ask.py --user ingrid "How many holiday days do I get?"
Needs GEMINI_API_KEY in .env (see .env.example). Each call uses free-tier quota.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.pipeline import default_pipeline  # noqa: E402
from rag.retriever import UnknownUserError  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", required=True, help="username or user id from data/users.yaml")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        pipeline = default_pipeline(ROOT)
        r = pipeline.ask(args.user, args.question, k=args.k)
    except UnknownUserError as exc:
        sys.exit(f"DENIED: {exc}")
    except RuntimeError as exc:  # e.g. missing GEMINI_API_KEY
        sys.exit(f"ERROR: {exc}")

    print(f"User     : {args.user} ({r.user_id}), role = {r.role}")
    print(f"Question : {r.question}\n")
    print(r.answer)
    print()
    print(f"status   : {r.status}")
    print(f"citations: {', '.join(r.citations) or '-'}")
    if r.invalid_citations:
        print(f"removed  : {', '.join(r.invalid_citations)} (invalid citations)")
    print(f"retrieved: {', '.join(r.retrieved) or '-'}  ({r.hidden_count} chunks hidden by access rules)")
    tokens = f"{r.input_tokens} in / {r.output_tokens} out" if r.input_tokens is not None else "-"
    print(f"model    : {r.model or '-'}   latency: {r.latency_ms} ms   tokens: {tokens}")


if __name__ == "__main__":
    main()
