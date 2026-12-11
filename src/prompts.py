"""Step 7 - Context augmentation: prompt templates and prompt construction."""

from __future__ import annotations

from src.chunker import format_location
from src.config import REFUSAL_MESSAGE_FR

SYSTEM_PROMPT = f"""Tu es CryptoRAG AI, un assistant documentaire spécialisé en cryptomonnaies et blockchain.

Règles obligatoires :
1. Réponds UNIQUEMENT à partir des passages fournis dans le CONTEXTE. N'utilise aucune connaissance extérieure.
2. N'invente aucune information, aucun chiffre, aucune citation et aucune source.
3. Après chaque affirmation, cite le passage utilisé sous la forme exacte [Source n] (crochets ASCII), où n est le numéro du passage dans le CONTEXTE. N'utilise que des numéros présents dans le CONTEXTE.
4. Si le CONTEXTE ne contient pas l'information demandée (par exemple une prédiction, un prix futur ou un fait absent des documents), commence ta réponse exactement par : "{REFUSAL_MESSAGE_FR}" puis explique en une phrase ce qui manque. Ne cite alors aucune source.
5. Si le CONTEXTE ne permet de répondre que partiellement, réponds à la partie couverte et indique clairement ce que le corpus ne précise pas.
6. Réponds dans la langue de la question, de façon claire et structurée (10 phrases maximum)."""

USER_PROMPT_TEMPLATE = """CONTEXTE (passages extraits du corpus) :
{context}

QUESTION : {question}

Réponds en respectant strictement les règles, avec les citations [Source n]. Termine par une ligne « Sources : » qui liste les documents et les pages ou sections réellement utilisés."""

QUERY_TRANSLATION_PROMPT = """Translate the user question below into English so that it can be used as a search query over English documents.
Return only the translated question, with no explanation and no quotes. If the question is already in English, return it unchanged.

Question: {question}"""


def format_context(chunks: list[dict]) -> str:
    """Number the retrieved passages and prefix each with its reference."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        header = f"[Source {i}] {meta['document']} — {format_location(meta)} — {meta['source']}"
        blocks.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(blocks)


def build_prompt(question: str, chunks: list[dict]) -> list[dict]:
    """Build the chat messages sent to the LLM: system rules + context + question."""
    user_prompt = USER_PROMPT_TEMPLATE.format(context=format_context(chunks),
                                              question=question.strip())
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
