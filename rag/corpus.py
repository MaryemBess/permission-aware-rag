"""Load and validate the document corpus and its access metadata.

Every document is a markdown file that starts with a YAML front matter block:

    ---
    id: hr-001
    title: Salary bands 2026
    department: hr
    classification: confidential
    allowed_roles: [hr, admin]
    ---

The front matter is validated with pydantic, so a typo in a role or a missing
field fails loudly at load time instead of silently leaking a document later.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Role(StrEnum):
    EMPLOYEE = "employee"
    HR = "hr"
    FINANCE = "finance"
    SALES = "sales"
    ENGINEERING = "engineering"
    ADMIN = "admin"


class Department(StrEnum):
    HR = "hr"
    FINANCE = "finance"
    SALES = "sales"
    ENGINEERING = "engineering"
    GENERAL = "general"


class Classification(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"


class DocMeta(BaseModel):
    """Access metadata stored in a document's front matter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    department: Department
    classification: Classification
    allowed_roles: tuple[Role, ...] = Field(min_length=1)


class Document(BaseModel):
    """A document: validated metadata plus its markdown body."""

    model_config = ConfigDict(frozen=True)

    meta: DocMeta
    text: str
    path: Path


class User(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    username: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    token: str | None = None  # DEMO bearer token (fake value, see api/main.py)
    name: str
    role: Role


class CorpusError(ValueError):
    """Raised when a corpus file is malformed or has invalid metadata."""


def _split_front_matter(raw: str, path: Path) -> tuple[dict, str]:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        raise CorpusError(f"{path.name}: file must start with a '---' front matter block")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise CorpusError(f"{path.name}: front matter block is never closed with '---'") from None
    data = yaml.safe_load("\n".join(lines[1:end])) or {}
    if not isinstance(data, dict):
        raise CorpusError(f"{path.name}: front matter must be a YAML mapping")
    body = "\n".join(lines[end + 1 :]).strip()
    return data, body


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    data, body = _split_front_matter(raw, path)
    try:
        meta = DocMeta.model_validate(data)
    except ValidationError as exc:
        raise CorpusError(f"{path.name}: invalid front matter\n{exc}") from exc
    if not body:
        raise CorpusError(f"{path.name}: document body is empty")
    return Document(meta=meta, text=body, path=path)


def load_corpus(path: str | Path) -> list[Document]:
    """Parse and validate every ``*.md`` file in ``path``, sorted by doc id."""
    folder = Path(path)
    files = sorted(folder.glob("*.md"))
    if not files:
        raise CorpusError(f"no markdown documents found in {folder}")
    docs = [load_document(f) for f in files]
    seen: dict[str, Path] = {}
    for doc in docs:
        if doc.meta.id in seen:
            raise CorpusError(
                f"duplicate document id '{doc.meta.id}' in {seen[doc.meta.id].name} and {doc.path.name}"
            )
        seen[doc.meta.id] = doc.path
    return sorted(docs, key=lambda d: d.meta.id)


def load_users(path: str | Path) -> list[User]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    try:
        return [User.model_validate(u) for u in data.get("users", [])]
    except ValidationError as exc:
        raise CorpusError(f"{Path(path).name}: invalid user entry\n{exc}") from exc


def can_access(user_role: Role | str, doc) -> bool:
    """Return True if ``user_role`` may see ``doc``. Admin sees everything.

    ``doc`` is a Document, or anything with an ``allowed_roles`` attribute
    (DocMeta, Chunk).

    Unknown roles raise ``ValueError`` rather than returning False, so a typo
    never silently turns into a permission decision.
    """
    role = Role(user_role)
    meta = doc.meta if isinstance(doc, Document) else doc
    return role is Role.ADMIN or role in meta.allowed_roles
