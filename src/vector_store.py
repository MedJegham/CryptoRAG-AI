"""Step 5 - Indexing & storage in a persistent ChromaDB collection."""

from __future__ import annotations

import chromadb
import numpy as np

from src import config


def get_chroma_client() -> chromadb.PersistentClient:
    """Persistent client: the index is stored on disk in chroma_db/."""
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def build_vector_store(chunks: list[dict], embeddings: np.ndarray,
                       reset: bool = True) -> chromadb.Collection:
    """Store every chunk (text + metadata + pre-computed embedding) in Chroma.

    With reset=True the collection is deleted and rebuilt, which is how the
    index is refreshed when the corpus changes. The collection uses the cosine
    space of the HNSW index, so Chroma returns distance = 1 - cosine_similarity.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length")
    client = get_chroma_client()
    if reset:
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:  # collection did not exist yet
            pass
    collection = client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": config.DISTANCE_METRIC,
                  "embedding_model": config.EMBEDDING_MODEL},
    )
    batch = 500
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        collection.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[c["metadata"] for c in part],
            embeddings=embeddings[start:start + batch].tolist(),
        )
    return collection


def get_collection() -> chromadb.Collection:
    """Open the existing collection; raise a clear error if the index is absent."""
    client = get_chroma_client()
    try:
        collection = client.get_collection(config.COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            "Vector index not found. Build it with `python scripts/build_index.py`."
        ) from exc
    if collection.count() == 0:
        raise RuntimeError("The vector index is empty. Rebuild it with `python scripts/build_index.py`.")
    return collection


def collection_stats() -> dict:
    """Number of stored vectors, their real dimension and the index settings."""
    collection = get_collection()
    sample = collection.get(limit=1, include=["embeddings"])
    dimension = len(sample["embeddings"][0]) if len(sample["embeddings"]) else 0
    return {
        "collection": collection.name,
        "vectors": collection.count(),
        "dimension": dimension,
        "space": (collection.metadata or {}).get("hnsw:space", "l2"),
        "index_type": "HNSW",
    }
