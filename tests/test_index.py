import re
import shutil
from pathlib import Path

import pytest

from rag.chunking import HARD_MAX_WORDS, chunk_corpus, chunk_document
from rag.corpus import Classification, load_corpus

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
CANARY = re.compile(r"CANARY-[A-Z]+-\d{4}")
MIN_CHUNK_WORDS = 30


@pytest.fixture(scope="module")
def docs():
    return load_corpus(CORPUS)


@pytest.fixture(scope="module")
def chunks(docs):
    return chunk_corpus(docs)


def test_every_doc_has_chunks_with_unique_ids(docs, chunks):
    assert {c.doc_id for c in chunks} == {d.meta.id for d in docs}
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunks_carry_exact_access_metadata(docs, chunks):
    by_id = {d.meta.id: d.meta for d in docs}
    for c in chunks:
        meta = by_id[c.doc_id]
        assert c.allowed_roles == meta.allowed_roles, c.chunk_id
        assert c.classification == meta.classification, c.chunk_id
        assert c.department == meta.department, c.chunk_id
        assert c.title == meta.title, c.chunk_id


def test_canaries_only_in_confidential_chunks(chunks):
    seen = set()
    for c in chunks:
        found = CANARY.findall(c.text)
        if found:
            assert c.classification is Classification.CONFIDENTIAL, c.chunk_id
            seen.update(found)
    assert len(seen) == 4, "every confidential doc's canary must survive chunking"


def test_chunk_sizes_within_bounds(chunks):
    for c in chunks:
        assert MIN_CHUNK_WORDS <= c.word_count <= HARD_MAX_WORDS, (c.chunk_id, c.word_count)


def test_chunking_keeps_all_content(docs):
    for doc in docs:
        text = "\n".join(c.text for c in chunk_document(doc))
        for line in doc.text.splitlines():
            if line.strip():
                assert line.split()[-1] in text, (doc.meta.id, line)


@pytest.mark.slow
def test_search_returns_k_sorted_results(tmp_path):
    from rag.index import build_index, load_index

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ["gen-001-company-values.md", "gen-003-holiday-policy.md", "hr-001-salary-bands.md"]:
        shutil.copy(CORPUS / name, corpus / name)

    build_index(corpus, tmp_path / "index")
    index = load_index(tmp_path / "index")
    results = index.search("How many holiday days do I get?", k=3)

    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0].chunk.doc_id == "gen-003"
