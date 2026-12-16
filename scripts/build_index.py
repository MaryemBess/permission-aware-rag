"""Chunk the corpus, embed every chunk locally and save the index to data/index/.

Usage:  python scripts/build_index.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.index import build_index  # noqa: E402


def main() -> None:
    start = time.perf_counter()
    index = build_index(ROOT / "data" / "corpus", ROOT / "data" / "index")
    elapsed = time.perf_counter() - start
    m = index.manifest
    print(f"model          : {m['model']}")
    print(f"documents      : {m['num_docs']}")
    print(f"chunks         : {m['num_chunks']}")
    print(f"embedding dim  : {m['dim']}")
    print(f"time taken     : {elapsed:.1f} s")
    print(f"saved to       : {ROOT / 'data' / 'index'}")


if __name__ == "__main__":
    main()
