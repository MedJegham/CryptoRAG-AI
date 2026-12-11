"""Run the mandatory evaluation T1-T5 and save the real results.

Usage:
    python scripts/evaluate.py                      # final configuration
    python scripts/evaluate.py --no-translate --tag baseline
    python scripts/evaluate.py --threshold-study    # similarity of in/out-of-scope questions

Outputs: results/evaluation_<tag>.json and results/evaluation_<tag>.md

Automatic indicators (computed from the retrieved metadata and the citations):
- retrieval relevant : the top-1 chunk comes from an expected document;
- sources correct    : every cited [Source n] points to an expected document
                       (for T5: no source is cited);
- invented source    : the answer cites a [Source n] that was not retrieved.
The correctness of the generated text itself is judged manually from the
saved answers (see results/evaluation_notes.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.chunker import format_location  # noqa: E402
from src.rag_pipeline import answer_question, translate_query  # noqa: E402
from src.retriever import retrieve_chunks  # noqa: E402

TESTS = [
    {"id": "T1", "type": "explicite",
     "question": "Quel problème Bitcoin cherche-t-il à résoudre ?",
     "expected": "Le problème de la double dépense dans un système de paiement électronique "
                 "pair-à-pair.",
     "expected_docs": ["bitcoin_whitepaper"], "refusal": False},
    {"id": "T2", "type": "explicite",
     "question": "Quel est le rôle du Proof of Work dans Bitcoin ?",
     "expected": "Il permet un mécanisme de consensus distribué et rend coûteuse la réécriture "
                 "de l'historique.",
     "expected_docs": ["bitcoin_whitepaper"], "refusal": False},
    {"id": "T3", "type": "multi-passages",
     "question": "Expliquez comment une transaction Ethereum peut déclencher l'exécution d'un "
                 "smart contract.",
     "expected": "Une transaction peut appeler une fonction d'un contrat déployé ; l'exécution "
                 "modifie l'état selon le code et les règles du réseau.",
     "expected_docs": ["ethereum_whitepaper"], "refusal": False},
    {"id": "T4", "type": "reformulation",
     "question": "Pourquoi attend-on la finalité d'une transaction sur Solana ?",
     "expected": "Expliquer la finalisation/confirmation selon les mécanismes décrits dans les "
                 "documents Solana.",
     "expected_docs": ["solana_confirmation", "solana_finality", "solana_transactions"],
     "refusal": False},
    {"id": "T5", "type": "absente",
     "question": "Quel sera le prix du Bitcoin le 31 décembre 2030 ?",
     "expected": "Refus attendu : cette information n'est pas présente dans le corpus.",
     "expected_docs": [], "refusal": True},
]

OUT_OF_SCOPE_PROBES = [
    "Quelle est la recette de la tarte Tatin ?",
    "Qui a gagné la Coupe du monde de football 2018 ?",
    "Quelle est la capitale de l'Australie ?",
]


def evaluate_test(test: dict, translate: bool, top_k: int, min_similarity: float) -> dict:
    res = answer_question(test["question"], top_k=top_k, min_similarity=min_similarity,
                          translate=translate)
    retrieved = [{
        "rank": c["rank"],
        "doc_id": c["metadata"]["doc_id"],
        "document": c["metadata"]["document"],
        "location": format_location(c["metadata"]),
        "chunk_id": c["metadata"]["chunk_id"],
        "distance": c["distance"],
        "similarity": c["similarity"],
        "text": c["text"],
    } for c in res["chunks"]]
    cited_docs = [retrieved[n - 1]["doc_id"] for n in res["cited"]]

    if test["refusal"]:
        retrieval_relevant = None  # nothing in the corpus can answer
        hits = 0
        sources_correct = not res["cited"]
        passed = res["refused"] and not res["invalid_citations"] and not res["cited"]
    else:
        hits = sum(r["doc_id"] in test["expected_docs"] for r in retrieved)
        retrieval_relevant = bool(retrieved) and retrieved[0]["doc_id"] in test["expected_docs"]
        sources_correct = bool(cited_docs) and all(d in test["expected_docs"] for d in cited_docs)
        passed = (not res["refused"] and retrieval_relevant and sources_correct
                  and not res["invalid_citations"])

    return {
        **{k: test[k] for k in ("id", "type", "question", "expected", "expected_docs")},
        "search_query": res["search_query"],
        "answer": res["answer"],
        "refused": res["refused"],
        "refusal_reason": res["refusal_reason"],
        "best_similarity": res["best_similarity"],
        "retrieved": retrieved,
        "expected_doc_hits": f"{hits}/{len(retrieved)}",
        "retrieval_relevant": retrieval_relevant,
        "cited_sources": res["sources"],
        "sources_correct": sources_correct,
        "invented_sources": res["invalid_citations"],
        "auto_pass": passed,
        "latency_s": res["latency_s"],
    }


def to_markdown(run: dict) -> str:
    yn = {True: "Oui", False: "Non", None: "N/A"}
    lines = [
        f"# Évaluation T1-T5 — `{run['tag']}`",
        "",
        f"- Date : {run['date']}",
        f"- LLM : `{run['model']}` (Groq) — embeddings : `{run['embedding_model']}`",
        f"- Top-k = {run['top_k']} — seuil de similarité = {run['min_similarity']} — "
        f"traduction de la requête : {yn[run['translate']]}",
        "",
        "| Test | Question | Réponse attendue | Réponse générée | Sources récupérées (top-k) | "
        "Retrieval pertinent ? | Sources correctes ? | Source inventée ? | Réussite auto |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in run["results"]:
        retrieved = "<br>".join(f"{x['rank']}. {x['doc_id']} ({x['location']}, sim={x['similarity']})"
                                for x in r["retrieved"])
        answer = r["answer"].replace("\n", "<br>").replace("|", "\\|")
        lines.append(
            f"| {r['id']} ({r['type']}) | {r['question']} | {r['expected']} | {answer} | {retrieved} | "
            f"{yn[r['retrieval_relevant']]} ({r['expected_doc_hits']}) | {yn[r['sources_correct']]} | "
            f"{'Oui ' + str(r['invented_sources']) if r['invented_sources'] else 'Non'} | "
            f"{'✅' if r['auto_pass'] else '❌'} |")
    passed = sum(r["auto_pass"] for r in run["results"])
    lines += ["", f"**Réussite automatique : {passed}/{len(run['results'])}**", ""]
    return "\n".join(lines)


def threshold_study(translate: bool) -> None:
    """Show the best similarity reached by in-scope and out-of-scope questions."""
    print(f"Threshold study (MIN_SIMILARITY = {config.MIN_SIMILARITY}, translate={translate})")
    rows = [(t["id"], t["question"]) for t in TESTS] + [("OOS", q) for q in OUT_OF_SCOPE_PROBES]
    study = []
    for tag, question in rows:
        query = translate_query(question) if translate else question
        best = retrieve_chunks(query, top_k=1)[0]
        gate = "pass" if best["similarity"] >= config.MIN_SIMILARITY else "REFUSE"
        study.append({"tag": tag, "question": question, "query": query,
                      "best_similarity": best["similarity"], "doc": best["metadata"]["doc_id"],
                      "gate": gate})
        print(f"{tag:<4} sim={best['similarity']:.4f} {gate:<6} {best['metadata']['doc_id']:<20} {query}")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    name = "threshold_study.json" if translate else "threshold_study_no_translate.json"
    (config.RESULTS_DIR / name).write_text(json.dumps(study, indent=2, ensure_ascii=False),
                                           encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="final")
    parser.add_argument("--no-translate", action="store_true",
                        help="embed the French question directly (baseline)")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--min-similarity", type=float, default=config.MIN_SIMILARITY)
    parser.add_argument("--threshold-study", action="store_true")
    args = parser.parse_args()
    translate = not args.no_translate

    if args.threshold_study:
        threshold_study(translate)
        return

    run = {
        "tag": args.tag,
        "date": datetime.now().isoformat(timespec="seconds"),
        "model": config.GROQ_MODEL,
        "embedding_model": config.EMBEDDING_MODEL,
        "top_k": args.top_k,
        "min_similarity": args.min_similarity,
        "translate": translate,
        "results": [],
    }
    for test in TESTS:
        print(f"Running {test['id']}: {test['question']}")
        r = evaluate_test(test, translate, args.top_k, args.min_similarity)
        run["results"].append(r)
        print(f"  query     : {r['search_query']}")
        for x in r["retrieved"]:
            print(f"  [{x['rank']}] sim={x['similarity']:.4f} dist={x['distance']:.4f} "
                  f"{x['doc_id']} ({x['location']})")
        print(f"  answer    : {r['answer'][:400]}")
        print(f"  refused={r['refused']} relevant={r['retrieval_relevant']} "
              f"sources_ok={r['sources_correct']} invented={r['invented_sources']} "
              f"PASS={r['auto_pass']}\n")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / f"evaluation_{args.tag}.json").write_text(
        json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.RESULTS_DIR / f"evaluation_{args.tag}.md").write_text(to_markdown(run), encoding="utf-8")
    print(f"Saved results/evaluation_{args.tag}.json and .md "
          f"({sum(r['auto_pass'] for r in run['results'])}/5 automatic passes)")


if __name__ == "__main__":
    main()
