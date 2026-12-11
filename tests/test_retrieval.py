"""Tests for steps 4-6: embeddings, vector store and retrieval.

Requires the index: run `python scripts/build_index.py` first.
"""

import numpy as np
import pytest

from src import config
from src.embeddings import create_embeddings, get_embedding_dimension
from src.retriever import retrieve_chunks
from src.vector_store import collection_stats


def test_embedding_dimension_is_384_and_normalised():
    vectors = create_embeddings(["proof of work", "smart contract"])
    assert vectors.shape == (2, 384)
    assert get_embedding_dimension() == 384
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_index_contains_one_vector_per_chunk():
    stats = collection_stats()
    assert stats["vectors"] > 50
    assert stats["dimension"] == 384
    assert stats["space"] == "cosine"


def test_retrieve_returns_top_k_sorted_with_similarity():
    chunks = retrieve_chunks("What is the role of proof-of-work in Bitcoin?", top_k=config.TOP_K)
    assert len(chunks) == config.TOP_K
    distances = [c["distance"] for c in chunks]
    assert distances == sorted(distances)
    for c in chunks:
        assert c["similarity"] == pytest.approx(1 - c["distance"], abs=1e-3)
    assert chunks[0]["metadata"]["doc_id"] == "bitcoin_whitepaper"


def test_solana_question_retrieves_solana_docs():
    chunks = retrieve_chunks("Why wait for transaction finality on Solana?")
    assert all(c["metadata"]["doc_id"].startswith("solana") for c in chunks)


def test_out_of_scope_question_has_low_similarity():
    best = retrieve_chunks("What is the recipe for Tarte Tatin?", top_k=1)[0]
    assert best["similarity"] < config.MIN_SIMILARITY


def test_empty_query_is_rejected():
    with pytest.raises(ValueError):
        retrieve_chunks("   ")
