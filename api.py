"""
FastAPI поисковый сервис поверх Qdrant + EmbeddingGemma.

Эндпоинты:
    GET  /                      - redirect на /ui
    GET  /ui                    - HTML-интерфейс для тестирования
    GET  /health                - статус API и Qdrant
    GET  /stats                 - кол-во точек, модель, коллекции
    GET  /filters               - доступные категории/источники/языки
    POST /search                - семантический поиск

Модель EmbeddingGemma грузится один раз при старте приложения (~20 минут на CPU).
После загрузки каждый запрос — считанные миллисекунды на encode + Qdrant roundtrip.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sentence_transformers import SentenceTransformer


load_dotenv()

ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"

MODEL_NAME = os.getenv("MODEL_NAME", "google/embeddinggemma-300m")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLL_DOCS = "tourism_docs"
COLL_CHUNKS = "tourism_chunks"


state: dict = {
    "model": None,
    "qdrant": None,
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    print(f"[startup] Loading model {MODEL_NAME}...")
    state["model"] = SentenceTransformer(MODEL_NAME, device="cpu")
    print(f"[startup] Model loaded, dim={state['model'].get_sentence_embedding_dimension()}")

    print(f"[startup] Connecting to Qdrant at {QDRANT_URL}")
    state["qdrant"] = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, prefer_grpc=False)
    # ping
    cols = [c.name for c in state["qdrant"].get_collections().collections]
    print(f"[startup] Qdrant collections: {cols}")
    yield
    print("[shutdown]")


app = FastAPI(title="Kyrgyzstan Tourism Search", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Модели ----

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    k: int = Field(5, ge=1, le=50)
    mode: Literal["docs", "chunks"] = "docs"
    category: str | None = None
    language: str | None = None
    source_name: str | None = None


class SearchHit(BaseModel):
    score: float
    doc_id: str
    url: str
    title: str
    source_name: str
    source_category: str
    source_domain: str
    language: str
    snippet: str | None = None
    chunk_index: int | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    count: int
    hits: list[SearchHit]


# ---- Эндпоинты ----

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/ui")


@app.get("/ui", include_in_schema=False)
def ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    q = state.get("qdrant")
    m = state.get("model")
    try:
        cols = [c.name for c in q.get_collections().collections]
        qdrant_ok = True
    except Exception as e:
        cols = []
        qdrant_ok = False
    return {
        "status": "ok" if (m is not None and qdrant_ok) else "degraded",
        "model_loaded": m is not None,
        "qdrant_connected": qdrant_ok,
        "collections": cols,
    }


@app.get("/stats")
def stats():
    q: QdrantClient = state["qdrant"]
    out = {
        "model": MODEL_NAME,
        "embedding_dim": state["model"].get_sentence_embedding_dimension(),
        "qdrant_url": QDRANT_URL,
        "collections": {},
    }
    for name in (COLL_DOCS, COLL_CHUNKS):
        try:
            info = q.get_collection(name)
            out["collections"][name] = {
                "points": info.points_count,
                "status": str(info.status),
            }
        except Exception as e:
            out["collections"][name] = {"error": str(e)}
    return out


@app.get("/filters")
def filters():
    """Собирает списки фильтров, сканируя payload обеих коллекций."""
    q: QdrantClient = state["qdrant"]
    categories: set[str] = set()
    sources: set[str] = set()
    languages: set[str] = set()

    offset = None
    while True:
        records, offset = q.scroll(
            collection_name=COLL_DOCS,
            limit=200,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for r in records:
            p = r.payload or {}
            if p.get("source_category"):
                categories.add(p["source_category"])
            if p.get("source_name"):
                sources.add(p["source_name"])
            if p.get("language"):
                languages.add(p["language"])
        if offset is None:
            break

    return {
        "categories": sorted(categories),
        "sources": sorted(sources),
        "languages": sorted(languages),
    }


def _build_filter(
    category: str | None, language: str | None, source_name: str | None
) -> qm.Filter | None:
    must: list[qm.FieldCondition] = []
    if category:
        must.append(qm.FieldCondition(key="source_category", match=qm.MatchValue(value=category)))
    if language:
        must.append(qm.FieldCondition(key="language", match=qm.MatchValue(value=language)))
    if source_name:
        must.append(qm.FieldCondition(key="source_name", match=qm.MatchValue(value=source_name)))
    return qm.Filter(must=must) if must else None


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    model: SentenceTransformer = state["model"]
    q: QdrantClient = state["qdrant"]
    if model is None or q is None:
        raise HTTPException(status_code=503, detail="service not ready")

    vec = model.encode(
        [req.query],
        prompt_name="Retrieval-query",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].tolist()

    coll = COLL_DOCS if req.mode == "docs" else COLL_CHUNKS
    flt = _build_filter(req.category, req.language, req.source_name)

    hits = q.query_points(
        collection_name=coll,
        query=vec,
        limit=req.k,
        query_filter=flt,
        with_payload=True,
    ).points

    result: list[SearchHit] = []
    for h in hits:
        p = h.payload or {}
        result.append(
            SearchHit(
                score=float(h.score),
                doc_id=p.get("doc_id", ""),
                url=p.get("url", ""),
                title=p.get("title", "") or "",
                source_name=p.get("source_name", ""),
                source_category=p.get("source_category", ""),
                source_domain=p.get("source_domain", ""),
                language=p.get("language", ""),
                snippet=(p.get("text") or None) if req.mode == "chunks" else None,
                chunk_index=p.get("chunk_index") if req.mode == "chunks" else None,
            )
        )

    return SearchResponse(
        query=req.query, mode=req.mode, count=len(result), hits=result
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
