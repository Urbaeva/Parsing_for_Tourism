"""
Построение эмбеддингов для unified_data.json с помощью EmbeddingGemma.

Модель: google/embeddinggemma-300m — открытая мультиязычная модель Google
(Gemma 3, октябрь 2025), 308M параметров, 768-мерные векторы с MRL,
контекст 2048 токенов, поддержка 100+ языков (включая ru/en/ky).

Особенности:
- Для документов используется prompt_name="Retrieval-document"
- Длинные тексты разбиваются на чанки (~1500 символов с перекрытием 200)
- На каждый документ агрегируется один вектор (усреднённые чанки, нормированный)
- Сохраняются и чанки, и агрегат → можно использовать оба режима поиска
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).parent
INPUT_FILE = ROOT / "unified_data.json"
OUTPUT_FILE = ROOT / "embeddings.json"
NPY_FILE = ROOT / "embeddings.npy"

MODEL_NAME = "google/embeddinggemma-300m"

# Чанкование
CHUNK_SIZE = 1500          # символов на чанк
CHUNK_OVERLAP = 200        # перекрытие между соседними чанками
MAX_CHUNKS_PER_DOC = 8     # жёсткий лимит на всякий случай

BATCH_SIZE = 16            # на CPU больше — будет тормозить


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    step = size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + size]
        if len(chunk.strip()) < 50:
            break
        chunks.append(chunk)
        if len(chunks) >= MAX_CHUNKS_PER_DOC:
            break
    return chunks


def build_doc_payload(doc: dict) -> tuple[list[str], list[str]]:
    """Возвращает (chunk_texts, chunk_ids) для документа."""
    title = (doc.get("title") or "").strip()
    summary = (doc.get("summary") or "").strip()
    content = (doc.get("content") or "").strip()

    # первый чанк — заголовок + summary + начало контента (основной смысл)
    head_parts = []
    if title:
        head_parts.append(f"Title: {title}")
    if summary and summary != title:
        head_parts.append(f"Summary: {summary}")
    head = "\n".join(head_parts)

    chunks = chunk_text(content)
    if head:
        if chunks:
            chunks[0] = f"{head}\n\n{chunks[0]}"
        else:
            chunks = [head]

    chunk_ids = [f"{doc['id']}:{i}" for i in range(len(chunks))]
    return chunks, chunk_ids


def mean_pool_normalize(vectors: np.ndarray) -> np.ndarray:
    v = vectors.mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def main() -> None:
    print(f"Loading {INPUT_FILE.name}...", flush=True)
    with INPUT_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    docs = data["documents"]
    print(f"Documents: {len(docs)}", flush=True)

    print(f"Loading model: {MODEL_NAME} (first run will download ~600 MB)...", flush=True)
    t0 = time.time()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    dim = model.get_sentence_embedding_dimension()
    print(f"Model loaded in {time.time()-t0:.1f}s. Embedding dim = {dim}", flush=True)

    # собираем все чанки, запоминаем владельца
    all_chunk_texts: list[str] = []
    chunk_owner: list[int] = []           # индекс документа
    chunk_local_idx: list[int] = []       # порядковый номер чанка внутри документа

    for i, doc in enumerate(docs):
        chunks, _ = build_doc_payload(doc)
        for j, c in enumerate(chunks):
            all_chunk_texts.append(c)
            chunk_owner.append(i)
            chunk_local_idx.append(j)

    print(f"Total chunks: {len(all_chunk_texts)} "
          f"(avg {len(all_chunk_texts)/len(docs):.1f} per doc)", flush=True)

    # кодируем батчами с прогрессом
    t0 = time.time()
    print("Encoding chunks (this can take a few minutes on CPU)...", flush=True)
    chunk_vectors = model.encode(
        all_chunk_texts,
        prompt_name="Retrieval-document",
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    print(f"Encoded {len(all_chunk_texts)} chunks in {time.time()-t0:.1f}s", flush=True)

    # агрегируем в вектор документа
    doc_vectors = np.zeros((len(docs), dim), dtype=np.float32)
    doc_chunk_groups: list[list[int]] = [[] for _ in docs]
    for idx, owner in enumerate(chunk_owner):
        doc_chunk_groups[owner].append(idx)
    for i, group in enumerate(doc_chunk_groups):
        if group:
            doc_vectors[i] = mean_pool_normalize(chunk_vectors[group])

    # сохраняем: JSON с метаданными + NPY с векторами
    # в JSON держим и список чанков (с round для компактности), и агрегат
    records = []
    for i, doc in enumerate(docs):
        chunks: list[dict] = []
        for j, chunk_idx in enumerate(doc_chunk_groups[i]):
            chunks.append({
                "chunk_id": f"{doc['id']}:{j}",
                "text": all_chunk_texts[chunk_idx],
                "embedding": [round(float(x), 6) for x in chunk_vectors[chunk_idx].tolist()],
            })
        records.append({
            "id": doc["id"],
            "url": doc["url"],
            "title": doc.get("title"),
            "source": doc["source"],
            "language": doc.get("language"),
            "word_count": doc.get("word_count"),
            "doc_embedding": [round(float(x), 6) for x in doc_vectors[i].tolist()],
            "chunks": chunks,
        })

    payload = {
        "schema_version": "1.0",
        "model": MODEL_NAME,
        "embedding_dim": dim,
        "normalized": True,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "aggregation": "mean_pool_normalized",
        "prompt_name": "Retrieval-document",
        "total_documents": len(records),
        "total_chunks": len(all_chunk_texts),
        "documents": records,
    }

    print(f"Writing {OUTPUT_FILE.name}...", flush=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    # компактная бинарная копия для быстрого поиска
    np.savez(
        NPY_FILE.with_suffix(".npz"),
        doc_vectors=doc_vectors,
        chunk_vectors=chunk_vectors,
        chunk_owner=np.array(chunk_owner, dtype=np.int32),
        chunk_local_idx=np.array(chunk_local_idx, dtype=np.int32),
    )

    print(f"Done. JSON: {OUTPUT_FILE.name}, NPZ: embeddings.npz")
    print(f"  documents={len(records)}  chunks={len(all_chunk_texts)}  dim={dim}")


if __name__ == "__main__":
    main()
