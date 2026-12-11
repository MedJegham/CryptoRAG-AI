"""Step 4 - Embeddings with Sentence Transformers (all-MiniLM-L6-v2, 384 dims)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from src import config


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = config.EMBEDDING_MODEL) -> SentenceTransformer:
    """Load the embedding model once (downloaded from Hugging Face on first use)."""
    return SentenceTransformer(model_name, device="cpu")


def get_embedding_dimension() -> int:
    """Real dimension of the vectors produced by the model."""
    model = get_embedding_model()
    getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    return int(getter())


def create_embeddings(texts: list[str], batch_size: int = 32,
                      show_progress: bool = False) -> np.ndarray:
    """Embed a list of chunk texts. Vectors are L2-normalised (unit length),
    so the cosine similarity between two vectors equals their dot product."""
    model = get_embedding_model()
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=show_progress)


def text_for_embedding(chunk: dict) -> str:
    """Text actually embedded for a chunk: a short contextual header (document
    title + page or section) followed by the chunk text.

    Without the header, a passage of the Ethereum whitepaper that talks about
    Bitcoin looks as "Bitcoin-like" as the Bitcoin whitepaper itself. The
    header is only used for the vector; the stored text stays unchanged.
    """
    meta = chunk["metadata"]
    location = f"page {meta['page']}" if meta.get("page") else meta.get("section", "")
    return f"{meta['document']} | {location}\n{chunk['text']}"


def embed_query(question: str) -> np.ndarray:
    """Embed a user question with the same model as the chunks."""
    return create_embeddings([question])[0]
