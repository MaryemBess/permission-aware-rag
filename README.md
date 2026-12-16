# permission-aware-rag

A retrieval-augmented generation (RAG) service where **access control happens before the LLM ever sees a document**.

Every chunk carries access metadata (department, classification, allowed roles). Retrieval is filtered by the asking user's role, and an audit log records what was retrieved for whom. The demo corpus belongs to *Fjordline Foods*, an invented Nordic food company.

## Status

- [x] Step 1: fictional corpus with access metadata, loader + validation, tests
- [ ] Local embeddings (sentence-transformers, CPU) and role-filtered retrieval
- [ ] Answers with Gemini, audit log
- [ ] Evaluation: source recall and zero-leakage checks (canary strings)
- [ ] FastAPI service, CI with GitHub Actions
- [ ] Semantic cache and model routing

## Quick start (Windows / PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/show_corpus.py
python -m pytest -q
```

## Layout

```
data/corpus/     12 markdown documents with YAML front matter
data/users.yaml  6 fictional users, one role each
rag/corpus.py    front matter model, load_corpus(), can_access()
scripts/         small CLI helpers
tests/           pytest suite
```

## Access model

| Role | Sees |
|------|------|
| employee | public docs + internal general docs |
| hr / finance / sales / engineering | the above + docs that list their role |
| admin | everything |

Each confidential document contains a unique canary string (e.g. `CANARY-HR-7731`). If a canary ever appears in an answer to a user who should not see that document, it is a leak.
