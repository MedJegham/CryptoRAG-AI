"""Tests for step 3: chunking and metadata."""

from src import config
from src.chunker import format_location, merge_short_pieces, split_documents
from src.loader import load_documents

EXPECTED_KEYS = {"source", "document", "doc_id", "format", "page", "section", "chunk_id", "chunk_index"}


def test_chunks_respect_size_and_have_metadata():
    chunks = split_documents(load_documents())
    assert len(chunks) > 50
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"
    for c in chunks:
        assert set(c["metadata"]) == EXPECTED_KEYS
        assert c["metadata"]["chunk_id"] == c["id"]
        # merged headings may add at most MIN_CHUNK_CHARS characters
        assert config.MIN_CHUNK_CHARS <= len(c["text"]) <= config.CHUNK_SIZE + config.MIN_CHUNK_CHARS


def test_overlap_between_consecutive_chunks_of_a_long_page():
    page = {"document": "d", "doc_id": "d", "source": "s", "format": "PDF", "page": 1, "section": "",
            "text": " ".join(f"word{i}" for i in range(600))}
    chunks = split_documents([page], chunk_size=800, chunk_overlap=150)
    assert len(chunks) > 1
    first_tail = chunks[0]["text"][-100:]
    assert first_tail.split()[-1] in chunks[1]["text"]


def test_short_heading_is_merged_with_next_piece():
    merged = merge_short_pieces(["Conclusion", "x" * 300])
    assert merged == ["Conclusion\n\n" + "x" * 300]


def test_format_location():
    assert format_location({"page": 3, "section": ""}) == "p. 3"
    assert "Code Execution" in format_location({"page": 0, "section": "Code Execution"})
