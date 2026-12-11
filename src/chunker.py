"""Step 3 - Chunking & metadata.

Each page record (one PDF page or one HTML/Markdown section) is split with
LangChain's RecursiveCharacterTextSplitter. Splitting page by page guarantees
that every chunk belongs to exactly one page, so the page number stored in its
metadata is always exact.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def get_text_splitter(chunk_size: int = config.CHUNK_SIZE,
                      chunk_overlap: int = config.CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    """Recursive splitter: tries paragraph, line, sentence, then word boundaries."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,            # unit = characters
        separators=config.CHUNK_SEPARATORS,
        keep_separator=False,
    )


def merge_short_pieces(pieces: list[str],
                       min_chars: int = config.MIN_CHUNK_CHARS) -> list[str]:
    """Attach fragments shorter than min_chars (typically an isolated heading
    such as "Conclusion") to the next fragment of the same page, or to the
    previous one if it is the last fragment."""
    merged: list[str] = []
    carry = ""
    for piece in (p.strip() for p in pieces):
        if not piece:
            continue
        piece = f"{carry}\n\n{piece}" if carry else piece
        carry = ""
        if len(piece) < min_chars:
            carry = piece
        else:
            merged.append(piece)
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]}\n\n{carry}"
        else:
            merged.append(carry)
    return merged


def split_documents(pages: list[dict],
                    chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    """Split page records into chunks and attach metadata to each chunk.

    Returns a list of {"id", "text", "metadata"} where metadata contains:
    source (URL), document (title), doc_id, format, page, section,
    chunk_id and chunk_index (position of the chunk inside its document).
    """
    splitter = get_text_splitter(chunk_size, chunk_overlap)
    chunks: list[dict] = []
    counters: dict[str, int] = {}

    for page in pages:
        for piece in merge_short_pieces(splitter.split_text(page["text"])):
            index = counters.get(page["doc_id"], 0)
            counters[page["doc_id"]] = index + 1
            chunk_id = f"{page['doc_id']}_{index:04d}"
            chunks.append({
                "id": chunk_id,
                "text": piece,
                "metadata": {
                    "source": page["source"],
                    "document": page["document"],
                    "doc_id": page["doc_id"],
                    "format": page["format"],
                    "page": int(page["page"]),
                    "section": page["section"],
                    "chunk_id": chunk_id,
                    "chunk_index": index,
                },
            })
    return chunks


def format_location(metadata: dict) -> str:
    """Human-readable location of a chunk: 'p. 3' for PDFs, the section otherwise."""
    if metadata.get("page"):
        return f"p. {metadata['page']}"
    return f"section « {metadata['section']} »" if metadata.get("section") else "page web"
