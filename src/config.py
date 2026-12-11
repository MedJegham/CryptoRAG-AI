"""Centralised configuration for CryptoRAG AI.

Every tunable parameter of the RAG pipeline lives here so that the code, the
README and the answer sheet all refer to a single source of truth. Values can
be overridden with environment variables (see .env.example).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CORPUS_METADATA_PATH = DATA_DIR / "corpus_metadata.json"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
RESULTS_DIR = PROJECT_ROOT / "results"

# --------------------------------------------------------------------------- #
# Step 3 - Chunking
# --------------------------------------------------------------------------- #
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))          # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))    # characters
CHUNK_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
# Fragments shorter than this (isolated headings) are merged with the next one.
MIN_CHUNK_CHARS = 100

# Convention used to express HTML / Markdown pages as "page equivalents".
CHARS_PER_PAGE_EQUIVALENT = 3000

# --------------------------------------------------------------------------- #
# Step 4 - Embeddings
# --------------------------------------------------------------------------- #
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --------------------------------------------------------------------------- #
# Step 5 - Vector store
# --------------------------------------------------------------------------- #
COLLECTION_NAME = "cryptorag_corpus"
DISTANCE_METRIC = "cosine"  # Chroma returns distance = 1 - cosine_similarity

# --------------------------------------------------------------------------- #
# Step 6 - Retrieval
# --------------------------------------------------------------------------- #
TOP_K = int(os.getenv("TOP_K", 4))
# Relevance gate applied BEFORE calling the LLM: if the best retrieved chunk
# has a cosine similarity below this value, the question is considered out of
# the corpus scope and the assistant refuses without generating.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", 0.30))
# The corpus is in English while users may ask in French: the question is
# translated into English (by the LLM) before being embedded.
TRANSLATE_QUERY = os.getenv("TRANSLATE_QUERY", "true").lower() == "true"

# --------------------------------------------------------------------------- #
# Step 8 - Generation (Groq)
# --------------------------------------------------------------------------- #
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 1500))

# Message used whenever the corpus does not contain the answer.
REFUSAL_MESSAGE_FR = (
    "Je ne peux pas répondre à cette question à partir des documents du corpus : "
    "l'information n'y figure pas."
)
