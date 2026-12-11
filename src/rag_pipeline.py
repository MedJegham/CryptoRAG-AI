"""Step 8 - Answer generation and end-to-end RAG pipeline.

answer_question() chains the online steps:
    (optional) query translation -> retrieval (step 6) -> relevance gate
    -> prompt construction (step 7) -> LLM generation via Groq (step 8)
    -> citation check.
"""

from __future__ import annotations

import re
import time
from functools import lru_cache

from groq import Groq

from src import config
from src.chunker import format_location
from src.prompts import QUERY_TRANSLATION_PROMPT, build_prompt
from src.retriever import retrieve_chunks


class LLMError(RuntimeError):
    """Raised when the Groq API cannot be reached or returns an error."""


@lru_cache(maxsize=1)
def get_llm_client() -> Groq:
    if not config.GROQ_API_KEY:
        raise LLMError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return Groq(api_key=config.GROQ_API_KEY, timeout=60, max_retries=2)


def call_llm(messages: list[dict], max_tokens: int = config.LLM_MAX_TOKENS,
             reasoning_effort: str = "medium") -> str:
    """Send chat messages to the Groq model and return the text of the answer."""
    try:
        response = get_llm_client().chat.completions.create(
            model=config.GROQ_MODEL,
            messages=messages,
            temperature=config.LLM_TEMPERATURE,
            max_completion_tokens=max_tokens,
            extra_body={"reasoning_effort": reasoning_effort, "include_reasoning": False},
        )
    except LLMError:
        raise
    except Exception as exc:  # network error, invalid key, rate limit, unknown model...
        raise LLMError(f"Groq API error: {exc}") from exc
    content = response.choices[0].message.content or ""
    return content.strip()


def translate_query(question: str) -> str:
    """Translate the question into English (the language of the corpus) for retrieval.

    all-MiniLM-L6-v2 is an English model: a French question matches English
    chunks poorly. If translation fails, the original question is used.
    """
    try:
        prompt = QUERY_TRANSLATION_PROMPT.format(question=question.strip())
        translated = call_llm([{"role": "user", "content": prompt}], max_tokens=300,
                              reasoning_effort="low")
        return translated.strip().strip('"') or question
    except LLMError:
        return question


def is_relevant(chunks: list[dict], min_similarity: float = config.MIN_SIMILARITY) -> bool:
    """Relevance gate: the best chunk must reach the similarity threshold."""
    return bool(chunks) and chunks[0]["similarity"] >= min_similarity


def normalize_citations(answer: str) -> str:
    """Some models write citations with full-width brackets (【Source 1】):
    convert them to the expected [Source 1] format. An empty trailing
    "Sources :" line (left after a refusal) is removed."""
    answer = answer.replace("【", "[").replace("】", "]")
    return re.sub(r"\n\s*\**Sources?\s*:?\**\s*:?\s*$", "", answer.rstrip()).rstrip()


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Build the augmented prompt and generate the answer with the LLM."""
    return normalize_citations(call_llm(build_prompt(question, chunks)))


def extract_citations(answer: str) -> list[int]:
    """Numbers n cited as [Source n] (also handles "[Source 1, Source 3]" / "[Sources 1, 2]")."""
    numbers: set[int] = set()
    for group in re.findall(r"\[Sources?\s*([^\]]+)\]", answer, flags=re.I):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(numbers)


def is_refusal(answer: str) -> bool:
    """True when the model declared that the corpus does not contain the answer."""
    lowered = answer.lower()
    return (config.REFUSAL_MESSAGE_FR.lower()[:40] in lowered
            or "ne peux pas répondre" in lowered
            or "corpus ne permet pas" in lowered)


def answer_question(question: str,
                    top_k: int = config.TOP_K,
                    min_similarity: float = config.MIN_SIMILARITY,
                    translate: bool = config.TRANSLATE_QUERY) -> dict:
    """Run the full RAG pipeline for one question and return a result dict."""
    if not question or not question.strip():
        raise ValueError("La question est vide.")
    start = time.perf_counter()

    search_query = translate_query(question) if translate else question
    chunks = retrieve_chunks(search_query, top_k=top_k)
    best = chunks[0]["similarity"] if chunks else 0.0

    result = {
        "question": question,
        "search_query": search_query,
        "top_k": top_k,
        "min_similarity": min_similarity,
        "chunks": chunks,
        "best_similarity": best,
        "relevant": is_relevant(chunks, min_similarity),
        "model": config.GROQ_MODEL,
    }

    if not result["relevant"]:
        # Gate triggered: no LLM call, explicit refusal.
        result.update(answer=config.REFUSAL_MESSAGE_FR, refused=True, refusal_reason="threshold",
                      cited=[], invalid_citations=[], sources=[])
    else:
        answer = generate_answer(question, chunks)
        cited = extract_citations(answer)
        valid = [n for n in cited if 1 <= n <= len(chunks)]
        refused = is_refusal(answer)
        result.update(
            answer=answer,
            refused=refused,
            refusal_reason="llm" if refused else None,
            cited=valid,
            invalid_citations=[n for n in cited if n not in valid],  # invented sources
            sources=[{
                "number": n,
                "document": chunks[n - 1]["metadata"]["document"],
                "location": format_location(chunks[n - 1]["metadata"]),
                "url": chunks[n - 1]["metadata"]["source"],
            } for n in valid],
        )
    result["latency_s"] = round(time.perf_counter() - start, 2)
    return result
