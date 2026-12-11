"""Step 1 - Loading (and format-specific parsing) of the corpus documents.

The list of documents is read from data/corpus_metadata.json. Each document is
turned into a list of "page records": one record per PDF page, or one record
per section for HTML / Markdown pages (which have no page numbers).

A page record is a dict:
    {document, doc_id, source, format, page, section, text}
where `page` is the 1-based PDF page number (0 when not applicable) and
`section` is the heading of the HTML/Markdown section ("" for PDF pages).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pymupdf  # PyMuPDF
from bs4 import BeautifulSoup

from src import config
from src.preprocessing import (
    clean_mdx,
    clean_pdf_block,
    clean_text,
    has_unmapped_glyphs,
    is_figure_label,
    is_page_number,
    is_valid_page,
    remove_html_noise,
    strip_html_noise_strings,
)

logger = logging.getLogger(__name__)

HTML_BLOCK_TAGS = ["h2", "h3", "h4", "p", "li", "pre", "blockquote", "table"]


# --------------------------------------------------------------------------- #
# Corpus description
# --------------------------------------------------------------------------- #
def load_corpus_metadata(path: Path = config.CORPUS_METADATA_PATH) -> list[dict]:
    """Read the corpus description (title, URL, format, file name...)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus metadata not found: {path}. Run `python scripts/download_corpus.py`."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)["documents"]


# --------------------------------------------------------------------------- #
# Format-specific extraction
# --------------------------------------------------------------------------- #
def extract_pdf_text(path: Path) -> list[tuple[int, str]]:
    """Extract the text of each PDF page with PyMuPDF.

    Text is read block by block (a block is roughly a paragraph) so that
    paragraph boundaries are preserved; isolated page numbers are dropped.
    Returns a list of (page_number, text) with 1-based page numbers.
    """
    pages = []
    with pymupdf.open(path) as pdf:
        for index, page in enumerate(pdf, start=1):
            blocks = page.get_text("blocks", sort=True)
            paragraphs = [
                clean_pdf_block(b[4])
                for b in blocks
                if b[6] == 0                       # b[6] == 0: text block (not an image)
                and b[4].strip()
                and not is_page_number(b[4])       # footer page numbers
                and not is_figure_label(b[4])      # labels inside diagrams
                and not has_unmapped_glyphs(b[4])  # formulas in unmapped math fonts
            ]
            pages.append((index, "\n\n".join(paragraphs)))
    return pages


def extract_html_text(path: Path, sections: list[str] | None = None) -> list[tuple[str, str]]:
    """Extract the main article of an HTML page, grouped by section.

    The page is parsed with BeautifulSoup; navigation, scripts and buttons are
    removed and only the <article> (or <main>) element is kept. Text is grouped
    under the nearest h2/h3 heading. If `sections` is given, only the h2
    sections whose title is in that list are kept.
    Returns a list of (section_label, text).
    """
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    root = soup.find("article") or soup.find("main") or soup.body
    if root is None:
        return []
    remove_html_noise(root)

    units: list[tuple[str, list[str]]] = []
    h2 = h3 = ""
    for el in root.find_all(HTML_BLOCK_TAGS):
        if el.find_parent(["p", "li", "table", "pre", "blockquote"]):
            continue  # nested element: already included with its parent
        text = strip_html_noise_strings(" ".join(el.get_text("").split()))
        if el.name == "h2":
            h2, h3 = text, ""
            units.append((h2, [text]))
            continue
        if el.name == "h3":
            h3 = text
            units.append((f"{h2} > {h3}", [text]))
            continue
        if sections is not None and h2 not in sections:
            continue
        if not units:
            units.append(("Introduction", []))
        if text:
            units[-1][1].append(text)

    result = []
    for label, paragraphs in units:
        if sections is not None and label.split(" > ")[0] not in sections:
            continue
        result.append((label, "\n\n".join(paragraphs)))
    return result


def extract_markdown_text(path: Path) -> list[tuple[str, str]]:
    """Extract the text of a Markdown/MDX documentation page, grouped by section.

    The YAML front-matter is removed (its title and description are kept as
    an introduction), JSX components are stripped by clean_mdx(), and the text
    is split on level-2/3 headings ("## ", "### ").
    Returns a list of (section_label, text).
    """
    raw = path.read_text(encoding="utf-8")
    title, description = path.stem, ""
    front = re.match(r"^---\n(.*?)\n---\n", raw, flags=re.S)
    if front:
        header = front.group(1)
        raw = raw[front.end():]
        m = re.search(r'^title:\s*"?(.+?)"?\s*$', header, flags=re.M)
        title = m.group(1) if m else title
        m = re.search(r"^description:\s*(.*?)(?=^\w[\w\"':-]*:|\Z)", header, flags=re.M | re.S)
        if m:
            description = " ".join(m.group(1).replace('"', "").split())

    text = clean_mdx(f"# {title}\n\n{description}\n\n{raw}")
    units, label, buffer = [], title, []
    for line in text.split("\n"):
        heading = re.match(r"^(#{2,3})\s+(.*)", line)
        if heading:
            units.append((label, "\n".join(buffer)))
            label = heading.group(2).strip() if heading.group(1) == "##" \
                else f"{label.split(' > ')[0]} > {heading.group(2).strip()}"
            buffer = [heading.group(2).strip()]
        else:
            buffer.append(line.lstrip("# ").strip() if line.startswith("# ") else line)
    units.append((label, "\n".join(buffer)))
    return units


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def load_document(doc: dict, documents_dir: Path = config.DOCUMENTS_DIR) -> list[dict]:
    """Load one document described in corpus_metadata.json into page records."""
    path = documents_dir / doc["file"]
    if not path.exists():
        raise FileNotFoundError(f"Document file missing: {path}")

    fmt = doc["format"].upper()
    if fmt == "PDF":
        raw_units = [(page, "", text) for page, text in extract_pdf_text(path)]
    elif fmt == "HTML":
        raw_units = [(0, sec, text) for sec, text in extract_html_text(path, doc.get("sections"))]
    elif fmt in {"MD", "MDX", "MARKDOWN"}:
        raw_units = [(0, sec, text) for sec, text in extract_markdown_text(path)]
    else:
        raise ValueError(f"Unsupported format: {doc['format']}")

    records = []
    for page, section, text in raw_units:
        text = clean_text(text)
        if not is_valid_page(text):
            logger.info("Skipping empty unit (%s, page=%s, section=%s)", doc["id"], page, section)
            continue
        records.append({
            "document": doc["title"],
            "doc_id": doc["id"],
            "source": doc["source_url"],
            "format": fmt,
            "page": page,
            "section": section,
            "text": text,
        })
    return records


def load_documents(documents_dir: Path = config.DOCUMENTS_DIR,
                   metadata_path: Path = config.CORPUS_METADATA_PATH) -> list[dict]:
    """Load every document of the corpus and return all page records."""
    records = []
    for doc in load_corpus_metadata(metadata_path):
        doc_records = load_document(doc, documents_dir)
        logger.info("Loaded %-28s %3d units", doc["id"], len(doc_records))
        records.extend(doc_records)
    if not records:
        raise ValueError("The corpus is empty: no text could be extracted.")
    return records
