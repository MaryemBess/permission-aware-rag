"""Split documents into overlapping chunks that each carry the doc's access metadata.

Strategy:
1. Split the body into lines, keeping markdown structure (tables, lists).
   Lines longer than MAX_WORDS - OVERLAP_WORDS are cut into word pieces.
2. Pack lines into chunks of at most MAX_WORDS words, starting a new chunk at a
   markdown heading once the current chunk is already reasonably full
   (>= MIN_WORDS_BEFORE_HEADING_BREAK), so sections stay together when possible.
3. Each new chunk starts with ~OVERLAP_WORDS words from the end of the previous one.
4. A tiny trailing chunk is merged into the previous one.

Access metadata (classification, allowed_roles, department) is copied onto every
chunk: retrieval works on chunks, so the permission check must never need to look
back at the parent document.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from rag.corpus import Classification, Department, Document, Role

MAX_WORDS = 180
OVERLAP_WORDS = 30
MIN_WORDS_BEFORE_HEADING_BREAK = 120
MIN_TAIL_WORDS = 60
HARD_MAX_WORDS = MAX_WORDS + MIN_TAIL_WORDS  # upper bound after merging a small tail


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    index: int
    title: str
    text: str
    department: Department
    classification: Classification
    allowed_roles: tuple[Role, ...]

    @property
    def word_count(self) -> int:
        return count_words(self.text)

    def embedding_text(self) -> str:
        """Text sent to the embedding model: title gives each chunk its context."""
        return f"{self.title}\n{self.text}"


def count_words(text: str) -> int:
    return len(text.split())


def _atomic_lines(body: str) -> list[str]:
    """Non-empty lines, with over-long lines cut into word pieces."""
    max_piece = MAX_WORDS - OVERLAP_WORDS
    out: list[str] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        words = line.split()
        if len(words) <= max_piece:
            out.append(line)
        else:
            out.extend(" ".join(words[i : i + max_piece]) for i in range(0, len(words), max_piece))
    return out


def _overlap_tail(lines: list[str]) -> list[str]:
    """Last lines of a chunk totalling at most OVERLAP_WORDS words."""
    tail: list[str] = []
    total = 0
    for line in reversed(lines):
        n = count_words(line)
        if total + n > OVERLAP_WORDS:
            if not tail:  # last line alone is too long: keep only its last words
                tail.append(" ".join(line.split()[-OVERLAP_WORDS:]))
            break
        tail.insert(0, line)
        total += n
    return tail


def _pack(lines: list[str]) -> list[list[str]]:
    chunks: list[list[str]] = []  # each item: lines of one chunk
    new_words: list[int] = []  # words in each chunk that are not overlap
    current: list[str] = []
    current_words = 0
    current_new = 0

    for line in lines:
        n = count_words(line)
        is_heading = line.lstrip().startswith("#")
        too_big = current_words + n > MAX_WORDS
        heading_break = is_heading and current_new >= MIN_WORDS_BEFORE_HEADING_BREAK
        if current and (too_big or heading_break):
            chunks.append(current)
            new_words.append(current_new)
            current = _overlap_tail(current)
            current_words = sum(count_words(x) for x in current)
            current_new = 0
        current.append(line)
        current_words += n
        current_new += n

    if current_new:
        if chunks and current_new < MIN_TAIL_WORDS:
            overlap = len(current) - _count_new_lines(current, current_new)
            chunks[-1] = chunks[-1] + current[overlap:]
        else:
            chunks.append(current)
    return chunks


def _count_new_lines(lines: list[str], new_word_count: int) -> int:
    """How many trailing lines make up the non-overlap part of a chunk."""
    total = 0
    for i, line in enumerate(reversed(lines), start=1):
        total += count_words(line)
        if total >= new_word_count:
            return i
    return len(lines)


def chunk_document(doc: Document) -> list[Chunk]:
    m = doc.meta
    return [
        Chunk(
            chunk_id=f"{m.id}#{i:02d}",
            doc_id=m.id,
            index=i,
            title=m.title,
            text="\n".join(lines),
            department=m.department,
            classification=m.classification,
            allowed_roles=m.allowed_roles,
        )
        for i, lines in enumerate(_pack(_atomic_lines(doc.text)))
    ]


def chunk_corpus(docs: list[Document]) -> list[Chunk]:
    return [c for doc in docs for c in chunk_document(doc)]
