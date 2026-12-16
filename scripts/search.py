"""Search the index (no access filtering yet).

Usage:  python scripts/search.py "What are the salary bands?"
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.index import load_index  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('usage: python scripts/search.py "your question"')
    sys.stdout.reconfigure(encoding="utf-8")
    query = " ".join(sys.argv[1:])
    index = load_index(ROOT / "data" / "index")
    print(f"Query: {query}\n")
    print(f"{'SCORE':<6} {'CHUNK':<13} {'CLASS':<13} {'ALLOWED ROLES':<34} TEXT")
    for r in index.search(query, k=5):
        c = r.chunk
        roles = ",".join(x.value for x in c.allowed_roles)
        preview = " ".join(c.text.split())[:100]
        print(f"{r.score:<6.3f} {c.chunk_id:<13} {c.classification.value:<13} {roles:<34} {preview}")


if __name__ == "__main__":
    main()
