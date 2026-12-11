"""Fill the answer sheet (Fiche_reponse_CryptoRAG_brouillon.docx) with the real results.

Usage:
    python scripts/fill_fiche.py           # writes final_outputs/Fiche_reponse_CryptoRAG.docx (+ .pdf)

The draft keeps its structure: every heading, question and table is preserved;
only the answer paragraphs, the table cells "à compléter" and the screenshot
placeholders are replaced. Numbers are read from results/*.json, the generated
answers are copied verbatim from results/evaluation_final.json, and the
screenshots come from screenshots/ (real captures of the running app).
The PDF is exported with Microsoft Word (pywin32), when available.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.prompts import SYSTEM_PROMPT  # noqa: E402

DRAFT = ROOT / "Fiche_reponse_CryptoRAG_brouillon.docx"
OUT_DIR = ROOT / "final_outputs"
OUT_DOCX = OUT_DIR / "Fiche_reponse_CryptoRAG_Mohamed_Jegham.docx"

# Identification (header table of the sheet)
MEMBERS = "Mohamed Jegham (monôme)"
GITHUB_URL = "https://github.com/MedJegham/CryptoRAG-AI"
SHOTS = ROOT / "screenshots"

STATS = json.loads((ROOT / "results" / "pipeline_stats.json").read_text(encoding="utf-8"))
EVAL = json.loads((ROOT / "results" / "evaluation_final.json").read_text(encoding="utf-8"))
CORPUS = json.loads(config.CORPUS_METADATA_PATH.read_text(encoding="utf-8"))["documents"]
RESULTS = {r["id"]: r for r in EVAL["results"]}


def fr(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "\u202f")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def set_text(paragraph, text: str) -> None:
    """Replace the text of a paragraph, keeping the formatting of its first run."""
    runs = paragraph.runs
    if not runs:
        paragraph.add_run(text)
        return
    runs[0].text = text
    for run in runs[1:]:
        run._r.getparent().remove(run._r)


def find_paragraph(document, prefix: str, occurrence: int = 0):
    matches = [p for p in document.paragraphs if p.text.strip().startswith(prefix)]
    if len(matches) <= occurrence:
        raise ValueError(f"Paragraph not found: {prefix!r}")
    return matches[occurrence]


def set_cell(cell, text: str, size: float | None = None) -> None:
    paragraph = cell.paragraphs[0]
    set_text(paragraph, text)
    for extra in cell.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    if size:
        for run in paragraph.runs:
            run.font.size = Pt(size)


def clean_answer(answer: str) -> str:
    """Generated answers are copied verbatim; only Markdown emphasis markers
    (** **) are removed because Word does not render Markdown."""
    return re.sub(r"\*\*(.+?)\*\*", r"\1", answer).replace("  \n", "\n").strip()


def fill_capture(table, images: list[tuple], max_w: float = 24.0, max_h: float = 14.5) -> None:
    """Replace a 'CAPTURE À INSÉRER' placeholder by real screenshots + captions."""
    cell = table.rows[0].cells[0]
    for extra in cell.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    first = True
    for filename, caption, *limits in images:
        path = SHOTS / filename
        w_px, h_px = Image.open(path).size
        img_max_w, img_max_h = limits if limits else (max_w, max_h)
        width = min(img_max_w, img_max_h * w_px / h_px)
        paragraph = cell.paragraphs[0] if first else cell.add_paragraph()
        if first:
            for run in paragraph.runs:
                run._r.getparent().remove(run._r)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.add_run().add_picture(str(path), width=Cm(width))
        cap = cell.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cap.add_run(f"{caption} — capture réelle : screenshots/{filename}")
        run.italic = True
        run.font.size = Pt(8)
        first = False


# --------------------------------------------------------------------------- #
# Content
# --------------------------------------------------------------------------- #
SHORT_NAMES = {"bitcoin_whitepaper": "Bitcoin", "ethereum_whitepaper": "Ethereum",
               "solana_transactions": "Solana-Transactions", "solana_confirmation": "Solana-Confirmation",
               "solana_finality": "Solana-Finality"}


def retrieved_summary(r: dict) -> str:
    """Compact list of the retrieved chunks: rank, document, page/section, similarity."""
    def where(x: dict) -> str:
        loc = x["location"]
        if loc.startswith("p."):
            return loc
        return loc.removeprefix("section « ").removesuffix(" »").split(" > ")[-1]
    return " ; ".join(f"#{x['rank']} {SHORT_NAMES[x['doc_id']]} {where(x)} ({fr(x['similarity'])})"
                      for x in r["retrieved"])


def fill(document) -> None:
    by_id = {d["id"]: d for d in CORPUS}
    stats_docs = {d["id"]: d for d in STATS["documents"]}
    n_chunks = STATS["total_chunks"]
    n_vectors = STATS["index_vectors"]
    dim = STATS["embedding_dimension"]
    t1, t2, t3, t4, t5 = (RESULTS[f"T{i}"] for i in range(1, 6))

    # ---- Identification ------------------------------------------------------
    header = document.tables[0].rows[1].cells
    set_cell(header[1], MEMBERS)
    set_cell(header[2], GITHUB_URL)

    # ---- 1. Corpus ---------------------------------------------------------
    set_text(find_paragraph(document, "Réponse : CryptoRAG AI"),
             "Réponse : CryptoRAG AI est un assistant documentaire spécialisé dans les cryptomonnaies et la "
             "blockchain (Bitcoin, Ethereum, Solana : transactions, smart contracts, consensus et Proof of Work, "
             "confirmation et finalité). Il répond uniquement à partir d'un corpus de 5 documents officiels, "
             "cite le document et la page ou section utilisés, et refuse les questions dont la réponse est "
             "absente du corpus.")

    table = document.tables[1]
    rows = [
        ("bitcoin_whitepaper", "Bitcoin: A Peer-to-Peer Electronic Cash System (S. Nakamoto, 2008)",
         "PDF (texte extractible)", None),
        ("ethereum_whitepaper", "Ethereum Whitepaper – A Next-Generation Smart Contract and Decentralized "
         "Application Platform (V. Buterin, ethereum.org). Sections indexées : introduction, « Ethereum », "
         "conclusion", "HTML (page archivée)", None),
        ("solana_transactions", "Solana Documentation – Transactions", "Markdown / MDX (source officielle)",
         "core/transactions/index.mdx"),
        ("solana_confirmation", "Solana Documentation – Confirmation & finality",
         "Markdown / MDX (source officielle)", "core/transactions/confirmation.mdx"),
        ("solana_finality", "Solana Documentation – Settlement and finality",
         "Markdown / MDX (source officielle)", "defi/finality.mdx"),
    ]
    for row, (doc_id, title, fmt, mdx) in zip(table.rows[1:], rows):
        d, s = by_id[doc_id], stats_docs[doc_id]
        if d["format"] == "PDF":
            size = f"{d['pages']} pages ({d['size_bytes'] // 1024} Ko) – {s['chunks']} chunks"
        else:
            size = (f"≈ {d['pages']} page(s) équivalente(s) ({thousands(s['characters'])} caractères) – "
                    f"{s['chunks']} chunks")
        url = d["source_url"]
        if mdx:
            url += f"\nTéléchargé depuis : github.com/solana-foundation/solana-com (…/docs/en/{mdx})"
        for cell, value in zip(row.cells, (title, fmt, size, url)):
            set_cell(cell, value)

    note = document.paragraphs[[i for i, p in enumerate(document.paragraphs)
                                if p.text.startswith("Repérage dans le dépôt")][0] - 1]
    if not note.text.strip():
        run = note.add_run(
            f"Total : 5 documents, ≈ {STATS['total_pages']} pages (9 pages PDF + pages équivalentes pour le "
            f"web, 1 page équivalente = {config.CHARS_PER_PAGE_EQUIVALENT} caractères de texte nettoyé), "
            "récupérés le 11/12/2026 et archivés dans data/documents/ ; métadonnées dans "
            "data/corpus_metadata.json. Ethereum : seules l'introduction, la section « Ethereum » et la "
            "conclusion sont indexées pour respecter la limite de 40 pages. Solana : solana.com renvoie "
            "HTTP 429 aux requêtes automatisées ; la source MDX exacte des pages a été téléchargée depuis le "
            "dépôt GitHub officiel du site.")
        run.font.size = Pt(9)
        run.font.color.rgb = docx.shared.RGBColor(0x1F, 0x4E, 0x79)

    set_text(find_paragraph(document, "Repérage dans le dépôt", 0),
             "Repérage dans le dépôt : Fichier(s) Python : src/loader.py (+ scripts/download_corpus.py pour le "
             "téléchargement)    Fonction(s) : load_corpus_metadata(), load_document(), load_documents() ; "
             "download(), inline_mdx_snippets() dans scripts/download_corpus.py")

    fill_capture(document.tables[2], [("01_documents_charges.png",
                 "Onglet « Pipeline RAG », section 1 : documents chargés par load_documents()")])

    # ---- 2. Loading / parsing / preprocessing ----------------------------
    set_text(find_paragraph(document, "Réponse : PyMuPDF"),
             "Réponse : PyMuPDF (page.get_text(\"blocks\")) pour le PDF Bitcoin : texte extrait bloc par bloc "
             "avec le numéro de page. BeautifulSoup (html.parser) pour la page HTML Ethereum : seul l'élément "
             "<article> est conservé et le texte est regroupé par section h2/h3. Pages Solana (Markdown/MDX) : "
             "lecture du fichier, front-matter YAML (titre, description) et suppression des composants JSX par "
             "expressions régulières. Chaque format produit des unités (page PDF ou section) avec leurs "
             "métadonnées.")
    set_text(find_paragraph(document, "Réponse : Les contrôles porteront"),
             "Réponse : Problèmes réellement constatés. PDF : étiquettes des schémas extraites comme du texte "
             "(« Block », « Prev Hash Nonce », « Tx Tx … »), numéros de page, formules du §11 extraites en "
             "caractères non mappés (zone Unicode privée U+E000–U+F8FF), phrases coupées par des retours à la "
             "ligne, mots composés coupés en fin de ligne (« proof-⏎of-work »). HTML : textes d'interface "
             "(« Copy .md », « (opens in a new tab) »), navigation, boutons. MDX : composants JSX (<Frame>, "
             "<Card>, <Tooltip>), lignes coupées à 80 colonnes. Vérification : comparaison texte brut / texte "
             f"nettoyé dans l'application, {STATS['total_units']} unités non vides conservées, tests "
             "tests/test_loader.py.")
    set_text(find_paragraph(document, "Réponse : Le prétraitement normalisera"),
             "Réponse : PDF : extraction par blocs (un bloc ≈ un paragraphe), suppression des blocs de moins de "
             "4 mots hors titres numérotés (étiquettes de figures), des numéros de page et des blocs à glyphes "
             "non mappés ; le trait d'union de fin de ligne est conservé (les 3 cas du PDF sont des mots "
             "composés). Tous formats : normalisation Unicode NFKC, suppression des caractères de contrôle et "
             "espaces insécables, réduction des espaces et sauts de ligne multiples. HTML : suppression des "
             "balises script/nav/button/svg et des chaînes d'interface. MDX : suppression des imports, "
             "commentaires, cartes de navigation et balises JSX, code conservé, lignes recollées. Les unités "
             "de moins de 40 caractères utiles sont ignorées.")
    set_text(find_paragraph(document, "Repérage dans le dépôt", 1),
             "Repérage dans le dépôt : Fichier(s) Python : src/loader.py, src/preprocessing.py    Fonction(s) : "
             "extract_pdf_text(), extract_html_text(), extract_markdown_text() (loader.py) ; clean_text(), "
             "clean_pdf_block(), is_page_number(), is_figure_label(), has_unmapped_glyphs(), "
             "remove_html_noise(), strip_html_noise_strings(), clean_mdx(), unwrap_lines(), is_valid_page() "
             "(preprocessing.py)")
    fill_capture(document.tables[3], [("02_texte_pretraite.png",
                 "Section 2 : page 1 du PDF Bitcoin, texte brut PyMuPDF (gauche) et texte après clean_text() "
                 "(droite)")])

    # ---- 3. Chunking -------------------------------------------------------
    set_text(find_paragraph(document, "Réponse : Découpage récursif"),
             "Réponse : Découpage récursif avec RecursiveCharacterTextSplitter (langchain-text-splitters), "
             "séparateurs [\"\\n\\n\", \"\\n\", \". \", \" \", \"\"] : priorité aux paragraphes, puis aux lignes, "
             "phrases et mots, avec chevauchement. Le découpage est fait page par page (ou section par section) "
             "pour que chaque chunk ait une page exacte. Les fragments de moins de "
             f"{config.MIN_CHUNK_CHARS} caractères (titres isolés comme « Conclusion ») sont fusionnés avec le "
             "fragment suivant.")
    cl = STATS["chunk_length"]
    cells = document.tables[4].rows[1].cells
    set_cell(cells[0], str(STATS["chunk_size"]))
    set_cell(cells[1], str(STATS["chunk_overlap"]))
    set_cell(cells[2], "Caractères (length_function = len)")
    set_cell(cells[3], f"{n_chunks} (longueur min {cl['min']}, max {cl['max']}, moyenne {cl['mean']} car.)")
    set_text(find_paragraph(document, "Réponse : Chaque chunk conservera"),
             "Réponse : Chaque chunk a un identifiant unique et les métadonnées : source (URL d'origine), "
             "document (titre), doc_id, format (PDF / HTML / MD), page (numéro de page PDF, 0 si non "
             "applicable), section (titre h2/h3 pour HTML/Markdown), chunk_id (ex. bitcoin_whitepaper_0011) et "
             "chunk_index. Elles sont stockées dans ChromaDB et servent à citer « document — p. 3 » ou "
             "« document — section … ».")
    set_text(find_paragraph(document, "Repérage dans le dépôt", 2),
             "Repérage dans le dépôt : Fichier(s) Python : src/chunker.py    Fonction(s) : get_text_splitter(), "
             "merge_short_pieces(), split_documents(), format_location()")
    fill_capture(document.tables[5], [("03_chunks_metadonnees.png",
                 "Section 3 : deux chunks réels (bitcoin_whitepaper_0000 et _0001) avec contenu et métadonnées")],
                 max_h=15.5)

    # ---- 4. Embeddings / index ---------------------------------------------
    set_text(find_paragraph(document, "Réponse : sentence-transformers"),
             f"Réponse : sentence-transformers/all-MiniLM-L6-v2 (Sentence Transformers, CPU). Dimension mesurée : "
             f"{dim} (matrice d'embeddings {n_chunks} × {dim}). Vecteurs normalisés (norme 1). Texte vectorisé = "
             "en-tête contextuel « titre du document | page ou section » + texte du chunk ; le texte stocké reste "
             "le chunk seul.")
    set_text(find_paragraph(document, "Réponse : ChromaDB"),
             f"Réponse : ChromaDB 1.5.9, collection persistante « {STATS['index_collection']} » dans chroma_db/. "
             f"{n_vectors} vecteurs indexés (= {n_chunks} chunks), dimension {STATS['index_dimension']}. Index "
             "HNSW de Chroma, espace cosinus (hnsw:space = cosine) : la distance renvoyée vaut 1 − similarité "
             "cosinus. Reconstruction complète par scripts/build_index.py (collection supprimée puis recréée).")
    set_text(find_paragraph(document, "Repérage dans le dépôt", 3),
             "Repérage dans le dépôt : Fichier(s) Python : src/embeddings.py, src/vector_store.py, "
             "scripts/build_index.py    Fonction(s) : get_embedding_model(), text_for_embedding(), "
             "create_embeddings(), get_embedding_dimension() (embeddings.py) ; build_vector_store(), "
             "get_collection(), collection_stats() (vector_store.py) ; main() (build_index.py)")
    fill_capture(document.tables[6], [("04_vecteurs_dimension.png",
                 "Section 4 : vecteurs indexés dans ChromaDB, dimension et exemple de vecteur")])

    # ---- 5. Retrieval / augmentation / generation --------------------------
    set_text(find_paragraph(document, "Réponse : Recherche vectorielle"),
             f"Réponse : Recherche vectorielle dense (plus proches voisins, index HNSW, distance cosinus) dans "
             f"ChromaDB, Top-k = {config.TOP_K}. La question est d'abord traduite en anglais par le LLM (corpus "
             "et modèle d'embedding anglophones), puis vectorisée avec le même modèle. Pour chaque chunk, "
             "l'application affiche la distance cosinus renvoyée par Chroma et la similarité = 1 − distance. "
             f"Contrôle de pertinence : refus si la meilleure similarité est < {fr(config.MIN_SIMILARITY, 2)}.")
    set_text(find_paragraph(document, "Réponse : Fournisseur : Groq"),
             f"Réponse : Fournisseur : Groq (client Python groq 1.7.0). Modèle : {config.GROQ_MODEL}, vérifié "
             "dans la liste des modèles de l'API Groq le 11/12/2026 (llama-3.3-70b-versatile, envisagé dans le "
             f"brouillon, n'est plus proposé). Température {fr(config.LLM_TEMPERATURE, 1)}, max "
             f"{config.LLM_MAX_TOKENS} tokens, reasoning_effort = medium. Clé API dans .env (GROQ_API_KEY), "
             "fichier ignoré par Git.")
    rules = SYSTEM_PROMPT.split("\n")
    rule = {n: next(r for r in rules if r.startswith(f"{n}.")) for n in (1, 3, 4)}
    set_text(find_paragraph(document, "Template / extrait"),
             "Template / extrait (src/prompts.py) : SYSTEM : « Tu es CryptoRAG AI, un assistant documentaire "
             f"spécialisé en cryptomonnaies et blockchain. Règles obligatoires : {rule[1]} […] {rule[3]} "
             f"{rule[4]} […] » USER : « CONTEXTE (passages extraits du corpus) : {{context}} QUESTION : "
             "{question} Réponds en respectant strictement les règles, avec les citations [Source n]. Termine "
             "par une ligne « Sources : » qui liste les documents et les pages ou sections réellement "
             "utilisés. »")
    set_text(find_paragraph(document, "Le prompt sera construit"),
             "build_prompt() numérote les Top-k chunks et préfixe chacun de sa référence, par exemple "
             "« [Source 1] Bitcoin: A Peer-to-Peer Electronic Cash System — p. 3 — https://bitcoin.org/bitcoin.pdf », "
             "suivie du texte du chunk (passages séparés par « --- »). Le message système (règles) et le message "
             "utilisateur (contexte + question) sont envoyés au LLM. Après génération, les numéros [Source n] "
             "cités sont vérifiés : un numéro absent du contexte est signalé comme source inventée.")
    set_text(find_paragraph(document, "Réponse : L’application vérifiera") if any(
        p.text.startswith("Réponse : L’application vérifiera") for p in document.paragraphs)
        else find_paragraph(document, "Réponse : L'application vérifiera"),
        f"Réponse : Deux niveaux. (1) Avant génération, si la meilleure similarité cosinus est < "
        f"{fr(config.MIN_SIMILARITY, 2)} (MIN_SIMILARITY, configurable), l'application affiche le message de "
        "refus sans appeler le LLM ; questions hors domaine testées : similarité max 0,10 à 0,16. (2) Sinon, la "
        "règle 4 du prompt impose une phrase de refus fixe, détectée par is_refusal(), et aucune source n'est "
        f"citée. Pour T5, la similarité max vaut {fr(t5['best_similarity'])} : le seuil ne suffit pas "
        "(vocabulaire « Bitcoin » commun) et c'est le LLM qui refuse. Le refus n'est donc pas garanti à 100 % : "
        "il repose sur un seuil empirique et sur le respect du prompt.")
    set_text(find_paragraph(document, "Repérage dans le dépôt", 4),
             "Repérage dans le dépôt : Fichier(s) Python : src/retriever.py, src/prompts.py, src/rag_pipeline.py "
             "   Fonction(s) : retrieve_chunks() (retriever.py) ; format_context(), build_prompt() (prompts.py) ; "
             "translate_query(), is_relevant(), generate_answer(), call_llm(), extract_citations(), is_refusal(), "
             "answer_question() (rag_pipeline.py)")
    fill_capture(document.tables[7], [("05_question_topk_chunks.png",
                 "Question T2 et Top-4 chunks récupérés (mode diagnostic) : sources, pages, similarité et "
                 "distance cosinus")], max_h=15.5)
    fill_capture(document.tables[8], [
        ("06_reponse_sources.png", "Question T2, réponse finale avec citations [Source n] et sources affichées",
         24.0, 10.0),
        ("08_refus_question_absente.png", "Question absente du corpus (T5) : refus explicite, aucune source",
         18.0, 4.0),
    ])

    # ---- 6. Tests ----------------------------------------------------------
    table = document.tables[9]
    verdicts = {
        "T1": (f"Partiellement : 3/4 chunks Bitcoin (p. 3, p. 6, p. 1) + intro Ethereum au rang 2 ; les passages "
               f"qui nomment « the double-spending problem » (résumé, fin de l'introduction) ne sont pas "
               f"récupérés. Sim. max {fr(t1['best_similarity'])}.",
               "Partiellement : [Source 4] Bitcoin p. 1 correcte ; [Source 2] = intro du whitepaper Ethereum "
               "(document non attendu, mais l'affirmation y figure). Aucune source inventée. Réponse jugée "
               "partielle : la double dépense n'est pas nommée."),
        "T2": (f"Oui : 4/4 chunks Bitcoin p. 3 (sections 4 Proof-of-Work et 5 Network). "
               f"Sim. max {fr(t2['best_similarity'])}.",
               "Oui : 4 citations, toutes Bitcoin p. 3. Aucune source inventée. Réponse correcte."),
        "T3": (f"Oui : 4/4 chunks Ethereum (Blockchain and Mining, Accounts, Messages and Transactions, Code "
               f"Execution). Sim. max {fr(t3['best_similarity'])}.",
               "Oui : Sources 1 à 4, sections du whitepaper Ethereum. Aucune source inventée. Réponse correcte "
               "et multi-passages."),
        "T4": (f"Oui : 4/4 chunks Solana (Confirmation & finality ×2, Settlement and finality ×2). "
               f"Sim. max {fr(t4['best_similarity'])}.",
               "Oui : Sources 2, 3, 4 (documentation Solana). Aucune source inventée. Réponse correcte."),
        "T5": (f"Sans objet : aucun passage ne contient la réponse ; sim. max {fr(t5['best_similarity'])} > seuil "
               f"{fr(config.MIN_SIMILARITY, 2)} → refus produit par le LLM (règle 4 du prompt).",
               "Oui : aucune source citée, aucune source inventée. Refus correct."),
    }
    for row, test_id in zip(table.rows[1:], ["T1", "T2", "T3", "T4", "T5"]):
        r = RESULTS[test_id]
        set_cell(row.cells[3], clean_answer(r["answer"]), size=7.5)
        set_cell(row.cells[4], verdicts[test_id][0] + "\nChunks : " + retrieved_summary(r), size=7.5)
        set_cell(row.cells[5], verdicts[test_id][1], size=7.5)

    after = table._tbl.getnext()
    note = docx.text.paragraph.Paragraph(after, document._body)
    if not note.text.strip():
        run = note.add_run(
            f"Réponses copiées fidèlement depuis results/evaluation_final.json (exécution du "
            f"{EVAL['date'].replace('T', ' à ')}, {EVAL['model']}, Top-k = {EVAL['top_k']}, seuil "
            f"{fr(EVAL['min_similarity'], 2)}, traduction de la requête activée ; seuls les marqueurs Markdown ** "
            "ont été retirés). Historique sans masquage : 3/5 sans traduction (T1 refusé par le seuil, sim. "
            "0,294 ; T4 citations 【Source n】 non reconnues), 4/5 avec traduction, 4/5 avec en-têtes "
            "contextuels (retrieval amélioré pour T1 et T3) — détails dans results/evaluation_notes.md.")
        run.font.size = Pt(8)
        run.font.color.rgb = docx.shared.RGBColor(0x1F, 0x4E, 0x79)

    set_text(find_paragraph(document, "Réponse : À compléter après exécution des tests"),
             "Réponse : Test réussi : T3 (multi-passages). Les 4 chunks récupérés viennent du whitepaper "
             "Ethereum et la réponse les combine : transaction signée → message vers un compte contrat → "
             "exécution du code par l'EVM lors de la validation du bloc → modification de l'état, limitée par le "
             "gaz, chaque phrase étant sourcée. Test moins satisfaisant : T1. Les passages qui nomment « the "
             "double-spending problem » ne sont pas récupérés (requête vague, petit modèle d'embedding) : la "
             "réponse évoque le besoin d'un tiers de confiance sans nommer la double dépense. Sans traduction, "
             "T1 était même refusé (similarité 0,294 < 0,30).")
    set_text(find_paragraph(document, "Réponse : La principale limite attendue"),
             "Réponse : Principale limite : la qualité du retrieval, qui repose sur un petit modèle d'embedding "
             "anglophone et sur la seule similarité vectorielle (T1 manque le passage clé ; les questions en "
             "français exigent une traduction). Le seuil écarte les questions hors domaine mais pas une question "
             "du domaine sans réponse (T5 dépend du prompt). Amélioration : recherche hybride (vectorielle + "
             "BM25) suivie d'un reranking par cross-encoder, modèle d'embedding multilingue et évaluation "
             "automatique (RAGAS) sur un jeu de questions plus large.")
    fill_capture(document.tables[10], [("07_interface_complete.png",
                 "Interface complète en fonctionnement : paramètres, état du système, question T4, réponse, "
                 "sources et historique (3 échanges)")], max_h=15.5)

    set_text(find_paragraph(document, "STATUT DU DOCUMENT"),
             "STATUT DU DOCUMENT : VERSION FINALE — paramètres, fichiers et fonctions confirmés par le code "
             "exécuté ; nombres de chunks/vecteurs, réponses générées, évaluations et captures relevés après "
             "exécution réelle le 11/12/2026. Les captures montrent des exécutions de l'application distinctes "
             "de l'évaluation : la formulation des réponses peut légèrement varier (génération LLM).")


def export_pdf(docx_path: Path) -> Path | None:
    """Export the DOCX to PDF with Microsoft Word (Windows + pywin32)."""
    try:
        import win32com.client
    except ImportError:
        print("pywin32 not installed: PDF export skipped")
        return None
    pdf_path = docx_path.with_suffix(".pdf")
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    try:
        doc = word.Documents.Open(str(docx_path), ReadOnly=True)
        doc.SaveAs2(str(pdf_path), FileFormat=17)  # wdFormatPDF
        doc.Close(False)
    finally:
        word.Quit()
    return pdf_path


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    document = docx.Document(DRAFT)
    fill(document)
    document.save(OUT_DOCX)
    print("saved", OUT_DOCX.relative_to(ROOT))
    pdf = export_pdf(OUT_DOCX)
    if pdf:
        print("saved", pdf.relative_to(ROOT))


if __name__ == "__main__":
    main()
