"""Step 2 - Parsing & preprocessing: text cleaning helpers.

The loader (src/loader.py) extracts raw text from each format; the functions
below normalise it so that chunks contain readable, technical text only.
"""

from __future__ import annotations

import re
import unicodedata

from bs4 import BeautifulSoup

# Minimum number of characters for a page / section to be kept.
MIN_PAGE_CHARS = 40

# HTML elements that never contain document content.
HTML_NOISE_TAGS = ["script", "style", "noscript", "svg", "button", "nav", "aside",
                   "footer", "header", "form", "iframe"]

# Strings injected by ethereum.org around external links.
HTML_NOISE_STRINGS = ["(opens in a new tab)", "Copy .md"]


def clean_text(text: str) -> str:
    """Normalise raw extracted text (all formats).

    - Unicode NFKC normalisation (ligatures such as "ﬁ" -> "fi", full-width chars).
    - Removal of control characters, soft hyphens and zero-width characters.
    - Removal of line breaks after a hyphen ("proof-\\nof-work" -> "proof-of-work").
    - Collapsing of repeated spaces and of 3+ consecutive line breaks.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "").replace("​", "").replace("﻿", "")
    text = text.replace(" ", " ").replace("\t", " ")
    # Remove remaining control characters except newlines.
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)         # line break after a hyphen
    text = re.sub(r"[ ]{2,}", " ", text)                   # repeated spaces
    text = re.sub(r" *\n *", "\n", text)                    # spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)                  # repeated blank lines
    return text.strip()


def clean_pdf_block(block_text: str) -> str:
    """Turn a PyMuPDF text block (one paragraph) into a single line of text.

    In the Bitcoin PDF every hyphen found at a line end belongs to a compound
    word ("non-reversible", "proof-of-work"), so the hyphen is kept.
    """
    block_text = re.sub(r"(\w)-\n(\w)", r"\1-\2", block_text)
    return re.sub(r"\s*\n\s*", " ", block_text).strip()


def has_unmapped_glyphs(text: str) -> bool:
    """True if the text contains Unicode private-use characters (U+E000-U+F8FF).

    They come from PDF math fonts without a Unicode mapping: formulas are then
    extracted as unreadable symbols.
    """
    return any(0xE000 <= ord(ch) <= 0xF8FF for ch in text)


def is_figure_label(block_text: str) -> bool:
    """True for very short PDF blocks that are labels inside diagrams
    ("Block", "Prev Hash Nonce", "Tx Tx ..."), not section headings."""
    text = " ".join(block_text.split())
    if re.match(r"^\d+\.", text) or text in {"Abstract", "References"}:
        return False  # numbered section heading ("4. Proof-of-Work")
    return len(text.split()) < 4


def is_page_number(block_text: str) -> bool:
    """True for blocks that only contain a page number (PDF footers)."""
    return bool(re.fullmatch(r"\s*\d{1,3}\s*", block_text))


def remove_html_noise(soup: BeautifulSoup) -> BeautifulSoup:
    """Remove non-content HTML elements (scripts, navigation, buttons, icons...)."""
    for tag in soup.find_all(HTML_NOISE_TAGS):
        tag.decompose()
    return soup


def strip_html_noise_strings(text: str) -> str:
    """Remove UI strings (e.g. "(opens in a new tab)") left inside paragraphs."""
    for noise in HTML_NOISE_STRINGS:
        text = text.replace(noise, "")
    return re.sub(r"\s+([.,;:)])", r"\1", text)


def clean_mdx(text: str) -> str:
    """Convert an MDX documentation page (Markdown + JSX) into plain Markdown text.

    The Solana docs are written in MDX: Markdown mixed with React components
    (<Frame>, <Card>, <Tooltip>...). We keep the prose, headings, lists, tables
    and code, and drop the components, navigation cards and link targets.
    Fenced code blocks are kept verbatim (only their ``` fences are removed).
    """
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    cleaned = []
    for i, part in enumerate(parts):
        if i % 2 == 1:  # fenced code block: keep content, drop the fence lines
            lines = part.split("\n")
            cleaned.append("\n".join(lines[1:-1]))
        else:
            cleaned.append(_clean_mdx_prose(part))
    return clean_text("\n".join(cleaned))


def _clean_mdx_prose(text: str) -> str:
    """Strip JSX / Markdown syntax from the non-code parts of an MDX page."""
    # JSX comments {/* ... */}
    text = re.sub(r"\{/\*.*?\*/\}", "", text, flags=re.S)
    # import statements
    text = re.sub(r"^import .*?;\s*$", "", text, flags=re.M)
    # Navigation blocks: card grids and "You've used this in" boxes
    text = re.sub(r"<Columns\b.*?</Columns>", "", text, flags=re.S)
    text = re.sub(r'<div className="sol-usedin.*?</div>', "", text, flags=re.S)
    # Duplicated tooltip glosses shown only when JavaScript is disabled
    text = re.sub(r'<span className="nojs-only">.*?</span>', "", text, flags=re.S)
    # Self-closing components / images: <img ... />, <Short />
    text = re.sub(r"<[A-Za-z][\w.]*(\s[^<>]*)?/>", "", text, flags=re.S)
    # Remaining opening / closing tags: keep their inner text
    text = re.sub(r"</?[A-Za-z][\w.]*(\s[^<>]*)?>", "", text, flags=re.S)
    # Markdown links [label](target) -> label ; images ![alt](src) -> ""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    # Emphasis and inline code markers
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.S)
    text = re.sub(r"(?<![\w*])\*(\S[^*\n]*?)\*(?![\w*])", r"\1", text)
    text = text.replace("`", "")
    # Markdown tables: drop separator rows and padding
    text = re.sub(r"^\|?\s*:?-{3,}.*$", "", text, flags=re.M)
    text = re.sub(r"[ ]*\|[ ]*", " | ", text)
    return unwrap_lines(text)


def unwrap_lines(text: str) -> str:
    """Join hard-wrapped lines of a Markdown paragraph into one line.

    Documentation sources are wrapped at ~80 columns; a line is joined to the
    previous one unless it starts a new block (blank line, heading, list item,
    table row) or the previous line is a table row.
    """
    out: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        starts_block = (not stripped or re.match(r"^(#{1,6}\s|[-*+]\s|\d+\.\s|\|)", stripped))
        previous = out[-1].lstrip() if out else ""
        if previous and not starts_block and not re.match(r"^(\||#{1,6}\s)", previous):
            out[-1] = out[-1].rstrip() + " " + stripped
        else:
            out.append(stripped)
    return "\n".join(out)


def is_valid_page(text: str, min_chars: int = MIN_PAGE_CHARS) -> bool:
    """A page / section is kept only if it contains enough real text."""
    return len(re.sub(r"\W", "", text or "")) >= min_chars
