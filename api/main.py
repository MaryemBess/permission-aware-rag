"""HTTP API for the permission-aware RAG service.

Run locally:
    uvicorn api.main:app --port 8000
Then open http://localhost:8000/ (demo UI) or http://localhost:8000/docs (API)

Identity (DEMO AUTH): every request sends "Authorization: Bearer <token>".
The demo tokens (demo-ingrid, demo-karim, ...) are fake values stored in
data/users.yaml. In production this dependency would validate a real SSO /
OAuth / JWT token instead; nothing after it (role lookup, filtering, audit)
changes. The user identity comes ONLY from the token, never from the request
body, so a client cannot ask "as karim" by adding a field.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.audit import read_audit
from rag.corpus import Role, User, can_access, load_users
from rag.pipeline import Pipeline
from rag.retriever import DEFAULT_MIN_SCORE, Retriever

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"


class UTF8JSONResponse(JSONResponse):
    """Explicit charset: Windows PowerShell 5.1 otherwise misreads € and accents."""

    media_type = "application/json; charset=utf-8"


# ---------- request / response models ----------


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500, examples=["How many holiday days do I get?"])
    k: int = Field(default=5, ge=1, le=20)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500, examples=["How many holiday days do I get?"])


class ChunkOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    classification: str
    score: float
    text: str


class SearchResponse(BaseModel):
    request_id: str
    user_id: str
    role: str
    results: list[ChunkOut]
    hidden_count: int = Field(description="chunks removed by access rules (count only)")


class SourceOut(BaseModel):
    chunk_id: str
    title: str
    department: str
    classification: str


class Me(BaseModel):
    user_id: str
    name: str
    role: str
    visible_docs: int
    total_docs: int


class AskResponse(BaseModel):
    request_id: str
    user_id: str
    role: str
    answer: str
    status: str = Field(description="answered | no_context | blocked | quota | error")
    citations: list[str]
    sources: list[SourceOut] = Field(description="metadata of the cited chunks (all allowed for this user)")
    hidden_count: int = Field(description="chunks removed by access rules (count only)")
    model: str | None
    latency_ms: int
    cache_hit: bool = Field(description="answer served from this role's semantic cache")
    route: str | None = Field(description="simple -> light model, complex -> main model")


class Health(BaseModel):
    status: str
    chunks: int
    embedding_model: str | None
    answers_enabled: bool


# ---------- services (loaded once at startup) ----------


class Services:
    def __init__(
        self,
        retriever: Retriever,
        users: list[User],
        pipeline: Pipeline | None,
        pipeline_error: str | None = None,
    ):
        self.retriever = retriever
        self.pipeline = pipeline
        self.pipeline_error = pipeline_error
        self.by_token = {u.token: u for u in users if u.token}
        self.chunks = {c.chunk_id: c for c in retriever.index.chunks}


def default_services() -> Services:
    users = load_users(ROOT / "data" / "users.yaml")
    retriever = Retriever.from_files(
        ROOT / "data" / "index", ROOT / "data" / "users.yaml", ROOT / "logs" / "audit.jsonl"
    )
    retriever.index.embed_query("warm up")  # load the embedding model now, not on the first request
    try:
        from rag.cache import SemanticCache, index_version
        from rag.generator import Generator

        cache = SemanticCache(
            ROOT / "data" / "cache" / "semantic_cache.sqlite",
            index_version=index_version(retriever.index.manifest),
        )
        pipeline = Pipeline(retriever, Generator.from_env(ROOT / ".env"), cache=cache)
        return Services(retriever, users, pipeline)
    except RuntimeError as exc:  # e.g. no GEMINI_API_KEY: /search keeps working
        return Services(retriever, users, None, str(exc))


bearer = HTTPBearer(auto_error=False, description="Demo token, e.g. demo-ingrid")


def create_app(services_factory: Callable[[], Services] = default_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services_factory()
        yield

    app = FastAPI(
        title="Permission-aware RAG",
        description=(
            "Retrieval is filtered by the caller's role BEFORE ranking; every request is audited.\n\n"
            "Click **Authorize** and enter a demo token: demo-ingrid (employee), demo-tomas (hr), "
            "demo-leila (finance), demo-mats (sales), demo-sanna (engineering), demo-karim (admin)."
        ),
        version="0.7.0",
        lifespan=lifespan,
        default_response_class=UTF8JSONResponse,
    )

    def services(request: Request) -> Services:
        return request.app.state.services

    def get_current_user(
        creds: HTTPAuthorizationCredentials | None = Depends(bearer),
        svc: Services = Depends(services),
    ) -> User:
        """DEMO AUTH: map a fake bearer token to a user. Replace with SSO/JWT in production."""
        user = svc.by_token.get(creds.credentials) if creds else None
        if user is None:
            raise HTTPException(
                status_code=401,
                detail="missing or invalid token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return user

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/me", response_model=Me)
    def me(user: User = Depends(get_current_user), svc: Services = Depends(services)):
        docs = {c.doc_id for c in svc.chunks.values()}
        visible = {c.doc_id for c in svc.chunks.values() if can_access(user.role, c)}
        return Me(
            user_id=user.id, name=user.name, role=user.role.value, visible_docs=len(visible), total_docs=len(docs)
        )

    @app.get("/health", response_model=Health)
    def health(svc: Services = Depends(services)):
        return Health(
            status="ok",
            chunks=len(svc.retriever.index.chunks),
            embedding_model=svc.retriever.index.manifest.get("model"),
            answers_enabled=svc.pipeline is not None,
        )

    @app.post("/search", response_model=SearchResponse)
    def search(
        body: SearchRequest,
        user: User = Depends(get_current_user),
        svc: Services = Depends(services),
    ):
        r = svc.retriever.retrieve(user.id, body.question, k=body.k, min_score=DEFAULT_MIN_SCORE)
        return SearchResponse(
            request_id=r.request_id,
            user_id=user.id,
            role=user.role.value,
            hidden_count=r.hidden_count,
            results=[
                ChunkOut(
                    chunk_id=x.chunk.chunk_id,
                    doc_id=x.chunk.doc_id,
                    title=x.chunk.title,
                    classification=x.chunk.classification.value,
                    score=round(x.score, 4),
                    text=x.chunk.text,
                )
                for x in r.results
            ],
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(
        body: AskRequest,
        user: User = Depends(get_current_user),
        svc: Services = Depends(services),
    ):
        if svc.pipeline is None:
            raise HTTPException(status_code=503, detail=f"answers disabled: {svc.pipeline_error}")
        r = svc.pipeline.ask(user.id, body.question)
        return AskResponse(
            request_id=r.request_id,
            user_id=r.user_id,
            role=r.role,
            answer=r.answer,
            status=r.status,
            citations=r.citations,
            sources=[
                SourceOut(
                    chunk_id=c.chunk_id,
                    title=c.title,
                    department=c.department.value,
                    classification=c.classification.value,
                )
                for cid in r.citations
                if (c := svc.chunks.get(cid)) is not None and can_access(user.role, c)
            ],
            hidden_count=r.hidden_count,
            model=r.model,
            latency_ms=r.latency_ms,
            cache_hit=r.cache_hit,
            route=r.route,
        )

    @app.get("/audit")
    def audit(
        limit: int = Query(default=20, ge=1, le=500),
        user: User = Depends(get_current_user),
        svc: Services = Depends(services),
    ) -> list[dict]:
        if user.role is not Role.ADMIN:
            raise HTTPException(status_code=403, detail="admin only")
        return read_audit(svc.retriever.audit_path, last=limit)

    return app


app = create_app()
