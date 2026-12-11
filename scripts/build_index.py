"""Build (or rebuild) the vector index: steps 1 to 5 of the RAG pipeline.

Usage:
    python scripts/build_index.py

Prints intermediate results (documents, extracted text, chunks, embeddings,
vector count) and writes results/pipeline_stats.json, which is read by the
Streamlit app and quoted in the answer sheet.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.chunker import format_location, split_documents  # noqa: E402
from src.embeddings import create_embeddings, get_embedding_dimension, text_for_embedding  # noqa: E402
from src.loader import load_corpus_metadata, load_documents  # noqa: E402
from src.vector_store import build_vector_store, collection_stats  # noqa: E402

LINE = "=" * 78


def main() -> None:
    t0 = time.perf_counter()

    # ---------------- Step 1 + 2: loading, parsing, preprocessing ----------
    print(LINE, "\nSTEP 1-2  LOADING + PARSING & PREPROCESSING\n" + LINE)
    corpus = load_corpus_metadata()
    pages = load_documents()
    units = Counter(p["doc_id"] for p in pages)
    chars = Counter()
    for p in pages:
        chars[p["doc_id"]] += len(p["text"])
    for doc in corpus:
        print(f"- {doc['title'][:60]:<60} [{doc['format']}] {doc['pages']} p.  "
              f"units={units[doc['id']]:<3} chars={chars[doc['id']]:,}")
    print(f"Total units (pages / sections) kept: {len(pages)}")
    print("\nSample of cleaned text (Bitcoin whitepaper, page 1):")
    print(pages[0]["text"][:600], "...")

    # ---------------- Step 3: chunking -------------------------------------
    print(LINE, "\nSTEP 3  CHUNKING & METADATA\n" + LINE)
    chunks = split_documents(pages)
    per_doc = Counter(c["metadata"]["doc_id"] for c in chunks)
    lengths = [len(c["text"]) for c in chunks]
    print(f"chunk_size={config.CHUNK_SIZE} chunk_overlap={config.CHUNK_OVERLAP} (characters)")
    print(f"Total chunks: {len(chunks)}  | per document: {dict(per_doc)}")
    print(f"Chunk length: min={min(lengths)} max={max(lengths)} mean={sum(lengths)/len(lengths):.0f}")
    for c in (chunks[0], chunks[len(chunks) // 2]):
        print(f"\n[{c['id']}] {c['metadata']['document'][:50]} — {format_location(c['metadata'])}")
        print("metadata:", c["metadata"])
        print("text:", c["text"][:300].replace("\n", " "), "...")

    # ---------------- Step 4: embeddings -----------------------------------
    print(LINE, "\nSTEP 4  EMBEDDINGS\n" + LINE)
    embeddings = create_embeddings([text_for_embedding(c) for c in chunks], show_progress=True)
    print(f"Model: {config.EMBEDDING_MODEL}")
    print(f"Embeddings matrix shape: {embeddings.shape}  (model dimension = {get_embedding_dimension()})")
    print("Embedded text of chunk 0 (contextual header + text):", text_for_embedding(chunks[0])[:120].replace("\n", " | "), "...")
    print("Example vector (first 8 values of chunk 0):", [round(float(x), 4) for x in embeddings[0][:8]])

    # ---------------- Step 5: indexing -------------------------------------
    print(LINE, "\nSTEP 5  INDEXING & STORAGE (ChromaDB)\n" + LINE)
    build_vector_store(chunks, embeddings, reset=True)
    stats = collection_stats()
    print(f"Collection '{stats['collection']}' in {config.CHROMA_DIR.name}/ : "
          f"{stats['vectors']} vectors of dimension {stats['dimension']} "
          f"(space={stats['space']}, index={stats['index_type']} - ChromaDB)")

    summary = {
        "documents": [{"id": d["id"], "title": d["title"], "format": d["format"],
                       "pages": d["pages"], "units": units[d["id"]],
                       "characters": chars[d["id"]], "chunks": per_doc[d["id"]],
                       "source_url": d["source_url"]} for d in corpus],
        "total_pages": sum(d["pages"] for d in corpus),
        "total_units": len(pages),
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "total_chunks": len(chunks),
        "chunk_length": {"min": min(lengths), "max": max(lengths),
                         "mean": round(sum(lengths) / len(lengths))},
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_dimension": int(embeddings.shape[1]),
        **{f"index_{k}": v for k, v in stats.items()},
        "build_seconds": round(time.perf_counter() - t0, 1),
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "pipeline_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {summary['build_seconds']} s. Stats saved to results/pipeline_stats.json")


if __name__ == "__main__":
    main()
