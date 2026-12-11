"""Tests for steps 7-8: prompt construction, relevance gate, generation.

The last test calls the Groq API and is skipped when GROQ_API_KEY is absent.
"""

import pytest

from src import config
from src.prompts import SYSTEM_PROMPT, build_prompt
from src.rag_pipeline import (
    answer_question,
    extract_citations,
    is_refusal,
    is_relevant,
    normalize_citations,
)

FAKE_CHUNKS = [
    {"rank": 1, "text": "We propose a solution to the double-spending problem.", "distance": 0.4,
     "similarity": 0.6, "metadata": {"document": "Bitcoin whitepaper", "page": 1, "section": "",
                                     "source": "https://bitcoin.org/bitcoin.pdf", "chunk_id": "b_0"}},
    {"rank": 2, "text": "Contracts execute code when poked by a transaction.", "distance": 0.5,
     "similarity": 0.5, "metadata": {"document": "Ethereum whitepaper", "page": 0,
                                     "section": "Ethereum Accounts",
                                     "source": "https://ethereum.org/en/whitepaper/", "chunk_id": "e_0"}},
]


def test_build_prompt_contains_rules_context_question_and_references():
    messages = build_prompt("Quel problème ?", FAKE_CHUNKS)
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    user = messages[1]["content"]
    assert "[Source 1] Bitcoin whitepaper — p. 1 — https://bitcoin.org/bitcoin.pdf" in user
    assert "[Source 2] Ethereum whitepaper — section « Ethereum Accounts »" in user
    assert "double-spending" in user and "QUESTION : Quel problème ?" in user
    assert "UNIQUEMENT" in SYSTEM_PROMPT and config.REFUSAL_MESSAGE_FR in SYSTEM_PROMPT


def test_relevance_gate():
    assert is_relevant(FAKE_CHUNKS, 0.30)
    assert not is_relevant(FAKE_CHUNKS, 0.70)
    assert not is_relevant([], 0.30)


def test_citation_parsing_and_normalisation():
    answer = normalize_citations("A [Source 1]. B 【Source 3】. C [Sources 1, 2].\n\nSources :")
    assert extract_citations(answer) == [1, 2, 3]
    assert not answer.endswith("Sources :")


def test_refusal_detection():
    assert is_refusal(config.REFUSAL_MESSAGE_FR + " Rien sur le prix.")
    assert not is_refusal("Le Proof of Work sert au consensus [Source 1].")


def test_threshold_refusal_does_not_call_the_llm():
    result = answer_question("What is the recipe for Tarte Tatin?", translate=False)
    assert result["refused"] and result["refusal_reason"] == "threshold"
    assert result["sources"] == []


@pytest.mark.skipif(not config.GROQ_API_KEY, reason="GROQ_API_KEY not set")
def test_end_to_end_answer_with_valid_sources():
    result = answer_question("Quel est le rôle du Proof of Work dans Bitcoin ?")
    assert not result["refused"]
    assert result["cited"], "the answer must cite at least one source"
    assert result["invalid_citations"] == []
    assert all(s["document"].startswith("Bitcoin") for s in result["sources"])
