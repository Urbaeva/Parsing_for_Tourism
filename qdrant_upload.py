"""
Загрузка эмбеддингов в Qdrant.

По умолчанию использует локальное файловое хранилище (./qdrant_storage),
без Docker и Cloud. Чтобы подключиться к удалённому Qdrant, задай:
    QDRANT_URL=http://localhost:6333
    QDRANT_API_KEY=...   (только для Cloud)

Создаёт две коллекции:
    tourism_docs    — 361 точка, вектор документа (mean-pool чанков)
    tourism_chunks  — 1025 точек, вектор чанка + текст для сниппетов

Payload для фильтрации:
    source_name, source_category, source_domain, language, url, title
Плюс keyword-индексы по категории/источнику/языку.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


ROOT = Path(__file__).parent
JSON_FILE = ROOT / "embeddings.json"
NPZ_FILE = ROOT / "embeddings.npz"
LOCAL_STORAGE = ROOT / "qdrant_storage"

COLL_DOCS = "tourism_docs"
COLL_CHUNKS = "tourism_chunks"

VECTOR_DIM = 768
BATCH_SIZE = 128


def make_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if url:
        print(f"Connecting to Qdrant at {url}")
        return QdrantClient(url=url, api_key=api_key, prefer_grpc=False)
    print(f"Using local Qdrant at {LOCAL_STORAGE}")
    return QdrantClient(path=str(LOCAL_STORAGE))


def ensure_collection(client: QdrantClient, name: str) -> None:
    if client.collection_exists(name):
        print(f"  dropping existing collection: {name}")
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=qm.VectorParams(size=VECTOR_DIM, distance=qm.Distance.COSINE),
    )
    print(f"  created collection: {name} (dim={VECTOR_DIM}, cosine)")


def create_payload_indexes(client: QdrantClient, name: str, extra: list[str] | None = None) -> None:
    fields = ["source_name", "source_category", "source_domain", "language"] + (extra or [])
    for field in fields:
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
    print(f"  indexed payload fields: {fields}")


def upload_docs(client: QdrantClient, meta: dict, doc_vecs: np.ndarray) -> None:
    print(f"\n[{COLL_DOCS}] preparing...")
    ensure_collection(client, COLL_DOCS)

    points: list[qm.PointStruct] = []
    docs = meta["documents"]
    for i, doc in enumerate(docs):
        src = doc["source"]
        payload = {
            "doc_id": doc["id"],
            "url": doc["url"],
            "title": doc.get("title") or "",
            "source_name": src["name"],
            "source_category": src["category"],
            "source_domain": src["domain"],
            "source_description": src.get("description", ""),
            "language": doc.get("language") or "unknown",
            "word_count": doc.get("word_count") or 0,
            "n_chunks": len(doc.get("chunks") or []),
        }
        # id в Qdrant должен быть uint64/uuid → используем индекс
        points.append(
            qm.PointStruct(id=i, vector=doc_vecs[i].tolist(), payload=payload)
        )

    total = len(points)
    for start in range(0, total, BATCH_SIZE):
        batch = points[start : start + BATCH_SIZE]
        last = start + len(batch) >= total
        client.upsert(collection_name=COLL_DOCS, points=batch, wait=last)
        print(f"  upserted {start + len(batch)}/{total}")

    create_payload_indexes(client, COLL_DOCS)
    count = client.count(COLL_DOCS, exact=True).count
    print(f"  {COLL_DOCS} points: {count}")


def upload_chunks(
    client: QdrantClient,
    meta: dict,
    chunk_vecs: np.ndarray,
    chunk_owner: np.ndarray,
    chunk_local_idx: np.ndarray,
) -> None:
    print(f"\n[{COLL_CHUNKS}] preparing...")
    ensure_collection(client, COLL_CHUNKS)

    docs = meta["documents"]
    points: list[qm.PointStruct] = []
    total = int(chunk_vecs.shape[0])
    for i in range(total):
        owner = int(chunk_owner[i])
        li = int(chunk_local_idx[i])
        doc = docs[owner]
        src = doc["source"]
        chunk = doc["chunks"][li]
        # текст чанка может быть длинным — обрежем до 2000 символов для Qdrant payload
        text = chunk["text"]
        if len(text) > 2000:
            text = text[:2000]
        payload = {
            "doc_id": doc["id"],
            "chunk_id": chunk["chunk_id"],
            "chunk_index": li,
            "url": doc["url"],
            "title": doc.get("title") or "",
            "source_name": src["name"],
            "source_category": src["category"],
            "source_domain": src["domain"],
            "language": doc.get("language") or "unknown",
            "text": text,
        }
        points.append(
            qm.PointStruct(id=i, vector=chunk_vecs[i].tolist(), payload=payload)
        )

    for start in range(0, total, BATCH_SIZE):
        batch = points[start : start + BATCH_SIZE]
        last = start + len(batch) >= total
        client.upsert(collection_name=COLL_CHUNKS, points=batch, wait=last)
        print(f"  upserted {start + len(batch)}/{total}")

    create_payload_indexes(client, COLL_CHUNKS, extra=["doc_id"])
    count = client.count(COLL_CHUNKS, exact=True).count
    print(f"  {COLL_CHUNKS} points: {count}")


def main() -> None:
    print("Loading embeddings...")
    with JSON_FILE.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    npz = np.load(NPZ_FILE)
    doc_vecs = npz["doc_vectors"].astype(np.float32)
    chunk_vecs = npz["chunk_vectors"].astype(np.float32)
    chunk_owner = npz["chunk_owner"]
    chunk_local_idx = npz["chunk_local_idx"]

    print(f"  docs:   {doc_vecs.shape}")
    print(f"  chunks: {chunk_vecs.shape}")
    assert doc_vecs.shape[1] == VECTOR_DIM, "dim mismatch"

    client = make_client()

    upload_docs(client, meta, doc_vecs)
    upload_chunks(client, meta, chunk_vecs, chunk_owner, chunk_local_idx)

    print("\nDone.")
    print(f"Collections: {[c.name for c in client.get_collections().collections]}")


if __name__ == "__main__":
    main()
