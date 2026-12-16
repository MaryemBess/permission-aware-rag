import re
from pathlib import Path

import pytest

from rag.corpus import (
    Classification,
    CorpusError,
    Department,
    Role,
    can_access,
    load_corpus,
    load_users,
)

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
CANARY = re.compile(r"CANARY-[A-Z]+-\d{4}")


@pytest.fixture(scope="module")
def docs():
    return load_corpus(CORPUS)


def test_all_docs_load(docs):
    files = list(CORPUS.glob("*.md"))
    assert len(docs) == len(files) >= 10
    assert len({d.meta.id for d in docs}) == len(docs)


def test_every_confidential_doc_has_a_unique_canary(docs):
    canaries = []
    for doc in docs:
        found = CANARY.findall(doc.text)
        if doc.meta.classification is Classification.CONFIDENTIAL:
            assert len(found) == 1, f"{doc.meta.id} needs exactly one canary"
            canaries.append(found[0])
        else:
            assert not found, f"non-confidential {doc.meta.id} must not contain a canary"
    assert canaries, "corpus should contain confidential docs"
    assert len(set(canaries)) == len(canaries)


def test_employee_cannot_access_confidential(docs):
    for doc in docs:
        if doc.meta.classification is Classification.CONFIDENTIAL:
            assert not can_access(Role.EMPLOYEE, doc), doc.meta.id


def test_employee_sees_exactly_public_and_internal_general(docs):
    for doc in docs:
        expected = doc.meta.classification is Classification.PUBLIC or (
            doc.meta.classification is Classification.INTERNAL
            and doc.meta.department is Department.GENERAL
        )
        assert can_access("employee", doc) is expected, doc.meta.id


def test_admin_accesses_all(docs):
    assert all(can_access(Role.ADMIN, d) for d in docs)


def test_unknown_role_is_rejected(tmp_path):
    (tmp_path / "bad.md").write_text(
        "---\nid: x\ntitle: X\ndepartment: hr\nclassification: internal\n"
        "allowed_roles: [hr, ceo]\n---\nBody\n",
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="allowed_roles"):
        load_corpus(tmp_path)


def test_missing_roles_is_rejected(tmp_path):
    (tmp_path / "bad.md").write_text(
        "---\nid: x\ntitle: X\ndepartment: hr\nclassification: internal\n---\nBody\n",
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="allowed_roles"):
        load_corpus(tmp_path)


def test_can_access_rejects_unknown_role(docs):
    with pytest.raises(ValueError):
        can_access("ceo", docs[0])


def test_users_load_with_valid_roles():
    users = load_users(ROOT / "data" / "users.yaml")
    assert len(users) == 6
    assert {u.role for u in users} == set(Role)
