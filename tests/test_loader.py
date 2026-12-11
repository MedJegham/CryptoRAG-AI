"""Tests for steps 1-2: loading, parsing and preprocessing."""

from src.loader import extract_pdf_text, load_corpus_metadata, load_documents
from src import config
from src.preprocessing import clean_mdx, clean_text, is_figure_label, is_valid_page


def test_corpus_has_3_to_5_documents_with_a_pdf():
    corpus = load_corpus_metadata()
    assert 3 <= len(corpus) <= 5
    assert any(d["format"] == "PDF" for d in corpus)
    assert all(d["source_url"].startswith("https://") for d in corpus)
    total_pages = sum(d["pages"] for d in corpus)
    assert 15 <= total_pages <= 40


def test_pdf_pages_are_numbered_and_not_empty():
    pages = extract_pdf_text(config.DOCUMENTS_DIR / "bitcoin.pdf")
    assert [p for p, _ in pages] == list(range(1, 10))
    assert all(is_valid_page(text) for _, text in pages)
    assert "double-spending problem" in pages[0][1]


def test_load_documents_returns_records_with_metadata():
    records = load_documents()
    assert {r["doc_id"] for r in records} == {d["id"] for d in load_corpus_metadata()}
    for r in records:
        assert set(r) == {"document", "doc_id", "source", "format", "page", "section", "text"}
        assert is_valid_page(r["text"])
        assert (r["page"] > 0) == (r["format"] == "PDF")


def test_clean_text_normalises_whitespace_and_hyphens():
    raw = "proof-\nof-work  is  used\n\n\n\nﬁnal\x07"
    assert clean_text(raw) == "proof-of-work is used\n\nfinal"


def test_figure_labels_are_detected_but_not_headings():
    assert is_figure_label("Prev Hash\nNonce")
    assert not is_figure_label("4.\nProof-of-Work")


def test_clean_mdx_removes_components_and_keeps_code():
    mdx = ('import X from "/snippets/x.mdx";\n\n## Title\n\nSome **bold** text with a '
           '[link](/docs/a)\nwrapped line.\n\n<Columns><Card title="a">nav</Card></Columns>\n\n'
           '```ts\nconst x: Promise<Check> = f();\n```\n')
    out = clean_mdx(mdx)
    assert "import" not in out and "nav" not in out and "**" not in out
    assert "Some bold text with a link wrapped line." in out
    assert "Promise<Check>" in out
