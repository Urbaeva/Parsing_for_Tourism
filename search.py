"""
Семантический поиск по эмбеддингам EmbeddingGemma.

Использование:
    python search.py "что хочу найти"
    python search.py "ski resort" --k 10 --mode chunks

Режимы:
    --mode docs    - ищет по агрегированным векторам документов (по умолчанию)
    --mode chunks  - ищет по чанкам, возвращает сниппеты

Для query EmbeddingGemma ожидает prompt_name="Retrieval-query".
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).parent
JSON_FILE = ROOT / "embeddings.json"
NPZ_FILE = ROOT / "embeddings.npz"
MODEL_NAME = "google/embeddinggemma-300m"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", help="поисковый запрос")
    ap.add_argument("--k", type=int, default=5, help="сколько результатов")
    ap.add_argument(
        "--mode",
        choices=["docs", "chunks"],
        default="docs",
        help="искать по документам или по чанкам",
    )
    args = ap.parse_args()

    with JSON_FILE.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    npz = np.load(NPZ_FILE)
    doc_vecs = npz["doc_vectors"]           # (N_docs, 768)
    chunk_vecs = npz["chunk_vectors"]        # (N_chunks, 768)
    chunk_owner = npz["chunk_owner"]
    chunk_local_idx = npz["chunk_local_idx"]

    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    q_vec = model.encode(
        [args.query],
        prompt_name="Retrieval-query",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].astype(np.float32)

    if args.mode == "docs":
        scores = doc_vecs @ q_vec
        top = np.argsort(-scores)[: args.k]
        print(f"\nTop {args.k} documents for: {args.query!r}\n")
        for rank, i in enumerate(top, 1):
            doc = meta["documents"][int(i)]
            src = doc["source"]["name"]
            print(f"{rank}. [{scores[i]:.3f}] {doc['title'] or '(no title)'}")
            print(f"   {doc['url']}")
            print(f"   source: {src} / {doc['source']['category']} / lang={doc['language']}")
            print()
    else:
        scores = chunk_vecs @ q_vec
        top = np.argsort(-scores)[: args.k]
        print(f"\nTop {args.k} chunks for: {args.query!r}\n")
        for rank, i in enumerate(top, 1):
            owner = int(chunk_owner[i])
            li = int(chunk_local_idx[i])
            doc = meta["documents"][owner]
            chunk = doc["chunks"][li]
            snippet = chunk["text"][:250].replace("\n", " ")
            print(f"{rank}. [{scores[i]:.3f}] {doc['title'] or '(no title)'} "
                  f"(chunk {li+1}/{len(doc['chunks'])})")
            print(f"   {doc['url']}")
            print(f"   {snippet}...")
            print()


if __name__ == "__main__":
    main()
