# permission-aware-rag

A retrieval-augmented generation (RAG) service where **access control happens before the LLM ever sees a document**.

Every chunk carries access metadata (department, classification, allowed roles). Retrieval is filtered by the asking user's role, and an audit log records what was retrieved for whom. The demo corpus belongs to *Fjordline Foods*, an invented Nordic food company.

## Status

- [x] Step 1: fictional corpus with access metadata, loader + validation, tests
- [x] Step 2: chunking (access metadata on every chunk) + local embeddings index (numpy cosine)
- [x] Step 3: role filter BEFORE ranking, defense-in-depth guard, audit log (logs/audit.jsonl)
- [x] Step 4: cited answers with Gemini from allowed chunks only, citation check, canary guard, quota fallback
- [x] Step 5: evaluation - 31 golden cases, recall@5 / MRR / leakage grid, cached answer eval (see eval/report.md)
- [x] Step 6: FastAPI service (demo bearer tokens), GitHub Actions CI (ruff + tests), Dockerfile
- [ ] Semantic cache and model routing

## Quick start (Windows / PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/show_corpus.py
uvicorn api.main:app --port 8000      # then open http://localhost:8000/docs
python scripts/build_index.py      # downloads all-MiniLM-L6-v2 once (~90 MB)
python scripts/search.py "What are the salary bands?" --user ingrid
python scripts/show_audit.py
python eval/run_retrieval_eval.py   # free, no LLM
python eval/run_answer_eval.py      # uses LLM quota, answers cached
python scripts/ask.py --user ingrid "How many holiday days do I get?"   # needs .env
python -m pytest -q                # fast tests
python -m pytest -q -m slow        # loads the embedding model
```

## Layout

```
data/corpus/     12 markdown documents with YAML front matter
data/users.yaml  6 fictional users, one role each
rag/corpus.py    front matter model, load_corpus(), can_access()
rag/chunking.py  section-aware chunks (~120-180 words, 30-word overlap)
rag/embeddings.py  local sentence-transformers (EMBEDDING_MODEL env var)
rag/index.py     build_index(), load_index(), Index.search() (unfiltered, debug only)
rag/retriever.py Retriever.retrieve(user, query): filter by role, then rank
rag/audit.py     append-only JSONL audit log (hidden chunks: count only)
rag/generator.py prompt + Gemini client (fallback model on 429)
rag/pipeline.py  ask(): retrieve -> generate -> citation check + canary guard -> audit
data/index/      generated, git-ignored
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

## API (demo auth)

Start with `uvicorn api.main:app --port 8000` and open http://localhost:8000/docs. Click **Authorize** and use a demo token: `demo-ingrid` (employee), `demo-tomas` (hr), `demo-leila` (finance), `demo-mats` (sales), `demo-sanna` (engineering), `demo-karim` (admin).

| Endpoint | What it does |
|---|---|
| `GET /health` | status, number of chunks, whether answers are enabled |
| `POST /search` | allowed chunks only + how many were hidden |
| `POST /ask` | cited answer from allowed chunks |
| `GET /audit?limit=20` | last audit lines (admin only) |

**These tokens are DEMO authentication.** In production the `get_current_user` dependency would validate a real SSO/JWT token instead; role lookup, filtering and auditing stay exactly the same. Identity is taken only from the token, never from the request body.

## Docker

```bash
docker build -t permission-aware-rag .
docker run -p 8000:8000 -e GEMINI_API_KEY=your_key permission-aware-rag
```

The key is passed at run time and is never copied into the image.
