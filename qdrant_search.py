"""
Семантический поиск по Qdrant с фильтрами.

Использование:
    python qdrant_search.py "юрт-кемпы на Иссык-Куле"
    python qdrant_search.py "ski resort" --k 10 --mode chunks
    python qdrant_search.py "трекинг" --category specialized_adventure --lang ru

Первый запуск поднимает EmbeddingGemma в память (долго на CPU).
В продакшене держи модель в долгоживущем процессе (FastAPI/Flask).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).parent
LOCAL_STORAGE = ROOT / "qdrant_storage"

MODEL_NAME = "google/embeddinggemma-300m"
COLL_DOCS = "tourism_docs"
COLL_CHUNKS = "tourism_chunks"


def make_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if url:
        return QdrantClient(url=url, api_key=api_key, prefer_grpc=False)
    return QdrantClient(path=str(LOCAL_STORAGE))


def build_filter(category: str | None, lang: str | None, source: str | None) -> qm.Filter | None:
    must: list[qm.FieldCondition] = []
    if category:
        must.append(qm.FieldCondition(key="source_category", match=qm.MatchValue(value=category)))
    if lang:
        must.append(qm.FieldCondition(key="language", match=qm.MatchValue(value=lang)))
    if source:
        must.append(qm.FieldCondition(key="source_name", match=qm.MatchValue(value=source)))
    return qm.Filter(must=must) if must else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", choices=["docs", "chunks"], default="docs")
    ap.add_argument("--category", help="фильтр по source_category")
    ap.add_argument("--lang", help="фильтр по language (ru/en/ky/...)")
    ap.add_argument("--source", help="фильтр по source_name")
    args = ap.parse_args()

    client = make_client()
    coll = COLL_DOCS if args.mode == "docs" else COLL_CHUNKS

    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    q_vec = model.encode(
        [args.query],
        prompt_name="Retrieval-query",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].tolist()

    flt = build_filter(args.category, args.lang, args.source)
    hits = client.query_points(
        collection_name=coll,
        query=q_vec,
        limit=args.k,
        query_filter=flt,
        with_payload=True,
    ).points

    print(f"\nTop {len(hits)} from {coll} for: {args.query!r}")
    if flt:
        print(f"filters: category={args.category} lang={args.lang} source={args.source}")
    print()
    for rank, h in enumerate(hits, 1):
        p = h.payload or {}
        print(f"{rank}. [{h.score:.3f}] {p.get('title') or '(no title)'}")
        print(f"   {p.get('url')}")
        print(f"   source: {p.get('source_name')} / {p.get('source_category')} / lang={p.get('language')}")
        if args.mode == "chunks":
            snippet = (p.get("text") or "").replace("\n", " ")[:220]
            print(f"   {snippet}...")
        print()


if __name__ == "__main__":
    main()
