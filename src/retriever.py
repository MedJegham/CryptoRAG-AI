"""Step 6 - Retrieval: Top-k vector search in ChromaDB."""

from __future__ import annotations

from src import config
from src.embeddings import embed_query
from src.vector_store import get_collection


def retrieve_chunks(query: str, top_k: int = config.TOP_K) -> list[dict]:
    """Embed the query and return the top_k most similar chunks.

    Chroma returns a cosine *distance* (0 = identical direction, larger = less
    similar). We also report the cosine *similarity* = 1 - distance, which is
    the value compared with the relevance threshold.
    """
    if not query or not query.strip():
        raise ValueError("Empty query")
    collection = get_collection()
    vector = embed_query(query)
    result = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for rank, (text, meta, dist) in enumerate(zip(result["documents"][0],
                                                  result["metadatas"][0],
                                                  result["distances"][0]), start=1):
        chunks.append({
            "rank": rank,
            "text": text,
            "metadata": meta,
            "distance": round(float(dist), 4),
            "similarity": round(1.0 - float(dist), 4),
        })
    return chunks
