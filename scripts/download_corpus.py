"""Download (or re-download) the corpus documents and write corpus_metadata.json.

Usage:
    python scripts/download_corpus.py            # download missing files only
    python scripts/download_corpus.py --force    # re-download everything

Notes on the sources
- Bitcoin: official PDF hosted on bitcoin.org.
- Ethereum: the whitepaper page of ethereum.org is archived as HTML. Only the
  introduction, the core "Ethereum" section and the conclusion are indexed
  (see "sections") to keep the corpus within the 15-40 page limit.
- Solana: solana.com answers automated requests with HTTP 429, so the pages
  are retrieved from the official open-source repository of the site
  (github.com/solana-foundation/solana-com), which contains the exact MDX
  source rendered on solana.com. Shared snippets imported by the pages
  (`import X from "/snippets/..."`) are inlined so the archived file contains
  the same text as the rendered page.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.loader import load_document  # noqa: E402

SOLANA_RAW = ("https://raw.githubusercontent.com/solana-foundation/solana-com/main/"
              "apps/docs/content")

DOCUMENTS = [
    {
        "id": "bitcoin_whitepaper",
        "title": "Bitcoin: A Peer-to-Peer Electronic Cash System",
        "author": "Satoshi Nakamoto (2008)",
        "file": "bitcoin.pdf",
        "format": "PDF",
        "source_url": "https://bitcoin.org/bitcoin.pdf",
        "download_url": "https://bitcoin.org/bitcoin.pdf",
        "description": "Original Bitcoin whitepaper: double-spending problem, transactions, "
                       "timestamp server, proof-of-work, network, incentives, SPV, privacy.",
    },
    {
        "id": "ethereum_whitepaper",
        "title": "Ethereum Whitepaper - A Next-Generation Smart Contract and Decentralized "
                 "Application Platform",
        "author": "Vitalik Buterin (2014), ethereum.org",
        "file": "ethereum_whitepaper.html",
        "format": "HTML",
        "source_url": "https://ethereum.org/en/whitepaper/",
        "download_url": "https://ethereum.org/en/whitepaper/",
        "sections": [
            "A Next-Generation Smart Contract and Decentralized Application Platform",
            "Ethereum",
            "Conclusion",
        ],
        "description": "Ethereum whitepaper (ethereum.org). Indexed sections: introduction, "
                       "'Ethereum' (accounts, messages and transactions, state transition "
                       "function, code execution, blockchain and mining) and conclusion.",
    },
    {
        "id": "solana_transactions",
        "title": "Solana Documentation - Transactions",
        "author": "Solana Foundation, solana.com/docs",
        "file": "solana_transactions.md",
        "format": "MD",
        "source_url": "https://solana.com/docs/core/transactions",
        "download_url": f"{SOLANA_RAW}/docs/en/core/transactions/index.mdx",
        "description": "Solana transactions: instructions, signatures, atomic execution, "
                       "size limit, recent blockhash and expiry, limits.",
    },
    {
        "id": "solana_confirmation",
        "title": "Solana Documentation - Confirmation & finality",
        "author": "Solana Foundation, solana.com/docs",
        "file": "solana_confirmation.md",
        "format": "MD",
        "source_url": "https://solana.com/docs/core/transactions/confirmation",
        "download_url": f"{SOLANA_RAW}/docs/en/core/transactions/confirmation.mdx",
        "description": "Commitment levels (processed, confirmed, finalized), which level to "
                       "wait for, checking a payment, transaction expiry.",
    },
    {
        "id": "solana_finality",
        "title": "Solana Documentation - Settlement and finality",
        "author": "Solana Foundation, solana.com/docs",
        "file": "solana_finality.md",
        "format": "MD",
        "source_url": "https://solana.com/docs/defi/finality",
        "download_url": f"{SOLANA_RAW}/docs/en/defi/finality.mdx",
        "description": "Settlement vs finality, the three commitment levels, how a block "
                       "becomes final (Alpenglow certificates, stake thresholds), validity "
                       "window, protocol vs legal finality.",
    },
]


def fetch(url: str) -> bytes:
    """Download a URL with a plain HTTP GET (no browser emulation)."""
    request = urllib.request.Request(url, headers={"User-Agent": "CryptoRAG-AI corpus downloader"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def inline_mdx_snippets(mdx: str) -> str:
    """Replace `<Name />` components imported from /snippets/ by the snippet text."""
    imports = re.findall(r'^import (\w+) from "(/snippets/[^"]+)";\s*$', mdx, flags=re.M)
    for name, snippet_path in imports:
        snippet = fetch(f"{SOLANA_RAW}{snippet_path}").decode("utf-8")
        mdx = re.sub(rf"<{name}\s*/>", lambda _m, s=snippet: s, mdx)
    return mdx


def download(doc: dict, force: bool) -> None:
    target = config.DOCUMENTS_DIR / doc["file"]
    if target.exists() and not force:
        print(f"  = {doc['file']} already present")
        return
    data = fetch(doc["download_url"])
    if doc["format"] == "MD":
        data = inline_mdx_snippets(data.decode("utf-8")).encode("utf-8")
    target.write_bytes(data)
    doc["retrieved_at"] = date.today().isoformat()
    print(f"  + {doc['file']} downloaded ({len(data):,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download every document")
    args = parser.parse_args()
    config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    previous = {}
    if config.CORPUS_METADATA_PATH.exists():
        previous = {d["id"]: d for d in json.loads(
            config.CORPUS_METADATA_PATH.read_text(encoding="utf-8"))["documents"]}

    print("Downloading corpus...")
    total_pages = 0
    for doc in DOCUMENTS:
        doc["retrieved_at"] = previous.get(doc["id"], {}).get("retrieved_at", date.today().isoformat())
        download(doc, args.force)

        records = load_document(doc)
        chars = sum(len(r["text"]) for r in records)
        if doc["format"] == "PDF":
            import pymupdf
            with pymupdf.open(config.DOCUMENTS_DIR / doc["file"]) as pdf:
                doc["pages"] = pdf.page_count
            doc["pages_note"] = "real PDF pages"
        else:
            doc["pages"] = max(1, math.ceil(chars / config.CHARS_PER_PAGE_EQUIVALENT))
            doc["pages_note"] = (f"page equivalent ({config.CHARS_PER_PAGE_EQUIVALENT} "
                                 "characters of cleaned text per page)")
        doc["extracted_characters"] = chars
        doc["size_bytes"] = (config.DOCUMENTS_DIR / doc["file"]).stat().st_size
        total_pages += doc["pages"]
        print(f"    {doc['id']:<22} {doc['pages']:>3} pages, {chars:,} characters")

    if any(d["id"].startswith("solana") for d in DOCUMENTS):
        for doc in DOCUMENTS:
            if doc["id"].startswith("solana"):
                doc["retrieval_note"] = (
                    "solana.com returned HTTP 429 to automated requests; the page source was "
                    "downloaded from the official solana-foundation/solana-com GitHub repository "
                    "(download_url) and shared snippets were inlined.")

    payload = {
        "project": "CryptoRAG AI",
        "total_pages": total_pages,
        "documents": DOCUMENTS,
    }
    config.CORPUS_METADATA_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(f"Total: {len(DOCUMENTS)} documents, about {total_pages} pages")
    print(f"Metadata written to {config.CORPUS_METADATA_PATH.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
