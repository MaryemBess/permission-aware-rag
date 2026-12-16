"""Print the corpus access table and how many documents each user can see.

Usage:  python scripts/show_corpus.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.corpus import can_access, load_corpus, load_users  # noqa: E402


def main() -> None:
    docs = load_corpus(ROOT / "data" / "corpus")
    users = load_users(ROOT / "data" / "users.yaml")

    print(f"{'DOC ID':<10} {'CLASSIFICATION':<14} ALLOWED ROLES")
    print("-" * 60)
    for doc in docs:
        roles = ", ".join(r.value for r in doc.meta.allowed_roles)
        print(f"{doc.meta.id:<10} {doc.meta.classification.value:<14} {roles}")

    print()
    print(f"{'USER':<16} {'ROLE':<12} VISIBLE DOCS")
    print("-" * 60)
    for user in users:
        visible = [d.meta.id for d in docs if can_access(user.role, d)]
        print(f"{user.name:<16} {user.role.value:<12} {len(visible):>2}/{len(docs)}")


if __name__ == "__main__":
    main()
