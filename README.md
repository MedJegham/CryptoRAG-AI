# ⛓️ CryptoRAG AI

**Intelligent Cryptocurrency and Blockchain Document Assistant Using Retrieval-Augmented Generation**

Mini-projet du module *Prompt Engineering & Agentic IA* — 5ᵉ année Génie Informatique, spécialité Data Science (AU 2026/2027).

**Auteur :** Mohamed Jegham (monôme) — **Enseignante :** Dr Ing Rihab LAAJILI  
**Fiche-réponse :** [`final_outputs/Fiche_reponse_CryptoRAG_Mohamed_Jegham.pdf`](final_outputs/Fiche_reponse_CryptoRAG_Mohamed_Jegham.pdf)

![Interface](screenshots/07_interface_complete.png)

---

## 1. Problématique et objectifs

Les LLM généralistes répondent volontiers aux questions sur les cryptomonnaies, mais sans
indiquer d'où vient l'information et en inventant parfois des détails. **CryptoRAG AI** répond
**exclusivement** à partir d'un petit corpus documentaire fiable (whitepapers Bitcoin et Ethereum,
documentation officielle Solana), **cite ses sources** (document + page ou section) et **refuse**
de répondre lorsque le corpus ne contient pas l'information.

Thématiques couvertes : Bitcoin, Ethereum, Solana, blockchain, transactions, smart contracts,
mécanismes de consensus, Proof of Work, finalité et sécurité des transactions.

## 2. Fonctionnalités

- Champ de question + bouton **Envoyer**, questions d'exemple en un clic.
- Réponse générée avec citations `[Source n]` et cartes des **sources** (document, page/section, URL).
- **Mode diagnostic** : requête de recherche, Top-k chunks récupérés avec similarité **et** distance cosinus, `chunk_id`, contrôle de pertinence, temps de réponse.
- **Refus** explicite des questions hors corpus (seuil de similarité + règle du prompt).
- **Historique** des échanges conservé pendant la session (`st.session_state`).
- Onglet **Pipeline RAG** : documents chargés, texte brut vs nettoyé, chunks + métadonnées, nombre de vecteurs, dimension, exemple de vecteur.
- Onglet **Corpus** : documents, pages, chunks, URL, configuration du pipeline.
- Gestion des erreurs sans plantage : question vide, clé API absente, erreur Groq, index absent, documents manquants.

## 3. Architecture

```
CryptoRAG-AI/
├── app.py                     # Interface Streamlit
├── requirements.txt           # Dépendances d'exécution (versions testées)
├── requirements-dev.txt       # Outils de production des livrables (captures, fiche)
├── .env.example               # Modèle de configuration (copier en .env)
├── data/
│   ├── documents/             # Corpus archivé (PDF, HTML, Markdown)
│   └── corpus_metadata.json   # Titre, URL, format, pages, date de récupération, description
├── src/
│   ├── config.py              # Paramètres centralisés
│   ├── loader.py              # Étape 1 (+ parsing) : PDF / HTML / Markdown → pages ou sections
│   ├── preprocessing.py       # Étape 2 : nettoyage du texte
│   ├── chunker.py             # Étape 3 : découpage + métadonnées
│   ├── embeddings.py          # Étape 4 : Sentence Transformers
│   ├── vector_store.py        # Étape 5 : ChromaDB persistant
│   ├── retriever.py           # Étape 6 : recherche Top-k
│   ├── prompts.py             # Étape 7 : templates et construction du prompt
│   └── rag_pipeline.py        # Étape 8 : génération Groq + pipeline complet
├── scripts/
│   ├── download_corpus.py     # Téléchargement reproductible du corpus
│   ├── build_index.py         # Étapes 1 → 5 (reconstruction de l'index)
│   ├── evaluate.py            # Tests T1–T5 + étude du seuil
│   ├── take_screenshots.py    # Captures réelles de l'application (Playwright)
│   └── fill_fiche.py          # Remplissage de la fiche-réponse DOCX + export PDF
├── tests/                     # Tests unitaires pytest (22 tests)
├── chroma_db/                 # Index vectoriel persistant (103 vecteurs)
├── results/                   # Statistiques, résultats T1–T5, analyse
├── screenshots/               # Captures d'écran réelles
└── final_outputs/             # Livrables de remise (fiche DOCX + PDF, captures, évaluation)
```

## 4. Pipeline RAG

| Étape | Fichier → fonction | Détail |
|---|---|---|
| 1. Loading | `src/loader.py` → `load_documents()`, `load_document()` | lit `corpus_metadata.json`, une unité par page PDF ou par section HTML/Markdown |
| 2. Parsing & preprocessing | `src/loader.py` → `extract_pdf_text()`, `extract_html_text()`, `extract_markdown_text()` ; `src/preprocessing.py` → `clean_text()`, `clean_mdx()`, `remove_html_noise()`, `is_figure_label()`, `has_unmapped_glyphs()`, `is_valid_page()` | normalisation Unicode, espaces, sauts de ligne, étiquettes de figures, formules mal encodées, éléments HTML/JSX hors contenu, pages vides |
| 3. Chunking & metadata | `src/chunker.py` → `split_documents()`, `merge_short_pieces()` | `RecursiveCharacterTextSplitter`, 800 / 150 caractères, métadonnées `source, document, doc_id, format, page, section, chunk_id, chunk_index` |
| 4. Embeddings | `src/embeddings.py` → `create_embeddings()`, `text_for_embedding()` | `all-MiniLM-L6-v2`, vecteurs normalisés de dimension 384 |
| 5. Indexing & storage | `src/vector_store.py` → `build_vector_store()`, `collection_stats()` | collection ChromaDB persistante, index HNSW, espace cosinus |
| 6. Retrieval | `src/retriever.py` → `retrieve_chunks()` | Top-k = 4 ; distance cosinus (Chroma) **et** similarité = 1 − distance |
| 7. Context augmentation | `src/prompts.py` → `build_prompt()`, `format_context()` | passages numérotés `[Source n]` avec document, page/section et URL |
| 8. Answer generation | `src/rag_pipeline.py` → `answer_question()`, `generate_answer()`, `is_relevant()`, `translate_query()` | contrôle de pertinence, appel Groq, vérification des citations |

### Gestion des questions hors corpus (deux niveaux)

1. **Seuil de similarité** (`MIN_SIMILARITY = 0.30`, configurable) : si le meilleur chunk est
   sous le seuil, l'application refuse **sans appeler le LLM**.
2. **Règle du prompt** : le LLM doit commencer par une phrase de refus fixe si le contexte ne
   contient pas l'information ; l'application détecte ce refus (`is_refusal()`).

Les citations `[Source n]` produites sont vérifiées : un numéro qui ne correspond à aucun
passage récupéré est signalé comme **source inventée**.

## 5. Choix techniques

| Composant | Choix | Justification |
|---|---|---|
| Interface | Streamlit | interface web en Python pur, `session_state` pour l'historique |
| PDF | PyMuPDF | extraction rapide par blocs, numéros de page fiables |
| HTML | BeautifulSoup | extraction de l'`<article>` et suppression de la navigation |
| Chunking | LangChain Text Splitters | découpage récursif paragraphe → ligne → phrase → mot |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | léger (CPU), 384 dimensions, imposé par le sujet |
| Vector store | ChromaDB | persistant sur disque, métadonnées, distance cosinus, sans serveur |
| LLM | Groq `openai/gpt-oss-120b` | modèle disponible vérifié via l'API Groq le 11/12/2026 (`llama-3.3-70b-versatile`, envisagé dans le brouillon, n'est plus proposé) ; 131k tokens de contexte, réponses rapides |
| Configuration | python-dotenv | la clé API reste dans `.env`, ignoré par Git |

Deux améliorations ont été ajoutées après les premiers tests (voir §9) :
**traduction de la requête** en anglais avant l'embedding (le corpus et le modèle d'embedding sont
anglophones) et **en-tête contextuel** (titre + page/section) ajouté au texte embarqué de chaque chunk.

## 6. Corpus et sources

| Document | Format | Pages | Chunks | URL d'origine |
|---|---|---|---|---|
| Bitcoin: A Peer-to-Peer Electronic Cash System (S. Nakamoto, 2008) | PDF | 9 | 38 | https://bitcoin.org/bitcoin.pdf |
| Ethereum Whitepaper (V. Buterin, ethereum.org) — introduction, section « Ethereum », conclusion | HTML | ≈ 6* | 33 | https://ethereum.org/en/whitepaper/ |
| Solana Documentation — Transactions | Markdown | ≈ 1* | 5 | https://solana.com/docs/core/transactions |
| Solana Documentation — Confirmation & finality | Markdown | ≈ 2* | 10 | https://solana.com/docs/core/transactions/confirmation |
| Solana Documentation — Settlement and finality | Markdown | ≈ 3* | 17 | https://solana.com/docs/defi/finality |
| **Total** | | **≈ 21** | **103** | |

\* pages équivalentes : 3 000 caractères de texte nettoyé par page (les pages web n'ont pas de pagination).

- Les documents sont archivés dans `data/documents/` (récupérés le 11/12/2026) et décrits dans
  `data/corpus_metadata.json`.
- **Ethereum** : seules les sections introduction, « Ethereum » (comptes, messages et
  transactions, fonction de transition d'état, exécution du code, blockchain et minage) et
  conclusion sont indexées, pour rester dans la limite de 15 à 40 pages (le whitepaper complet
  représente ≈ 36 pages et reprend en partie le fonctionnement de Bitcoin).
- **Solana** : solana.com renvoie HTTP 429 aux requêtes automatisées. Les pages ont donc été
  récupérées depuis le dépôt open source officiel du site
  ([solana-foundation/solana-com](https://github.com/solana-foundation/solana-com),
  `apps/docs/content/docs/en/...`), qui contient la source MDX exacte des pages publiées ; les
  extraits partagés (`/snippets/...`) ont été intégrés. L'URL exacte de téléchargement est
  indiquée dans `download_url`.
- Pour re-télécharger le corpus : `python scripts/download_corpus.py --force`.

## 7. Installation

Prérequis : Python 3.11 (testé avec 3.11.9 sous Windows 10), une clé API Groq
(https://console.groq.com/keys).

```bash
git clone https://github.com/MedJegham/CryptoRAG-AI.git
cd CryptoRAG-AI
python -m venv .venv
# Windows : .venv\Scripts\activate      Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## 8. Configuration et exécution

```bash
cp .env.example .env          # Windows : copy .env.example .env
# puis éditer .env et renseigner GROQ_API_KEY=...

python scripts/build_index.py # (re)construit l'index ; déjà fourni dans chroma_db/
streamlit run app.py          # http://localhost:8501
```

Au premier lancement, le modèle d'embedding (≈ 90 Mo) est téléchargé depuis Hugging Face.
Tous les paramètres (chunk size, Top-k, seuil, modèle…) se trouvent dans `src/config.py` et
peuvent être surchargés dans `.env`. Après une modification du corpus, relancer
`python scripts/build_index.py` (la collection est supprimée puis reconstruite).

## 9. Tests et évaluation

```bash
pytest -q                                           # 22 tests unitaires
python scripts/evaluate.py                          # T1–T5 (configuration finale)
python scripts/evaluate.py --no-translate --tag baseline_no_translation
python scripts/evaluate.py --threshold-study        # comportement du seuil
```

Résultats réels (itération `final`, détails dans `results/evaluation_final.md` et analyse
manuelle dans `results/evaluation_notes.md`) :

| Test | Type | Retrieval | Réponse | Sources | Source inventée |
|---|---|---|---|---|---|
| T1 — Quel problème Bitcoin cherche-t-il à résoudre ? | explicite | partiel (3/4 Bitcoin) | partielle : tiers de confiance, double dépense non nommée | partiellement correctes | non |
| T2 — Rôle du Proof of Work dans Bitcoin | explicite | oui (4/4, p. 3) | correcte | correctes | non |
| T3 — Transaction Ethereum → smart contract | multi-passages | oui (4/4) | correcte | correctes | non |
| T4 — Finalité d'une transaction Solana | reformulation | oui (4/4) | correcte | correctes | non |
| T5 — Prix du Bitcoin au 31/12/2030 | absente | — | refus | aucune source | non |

Évolution : 3/5 (baseline, question française embarquée directement) → 4/5 (traduction de la
requête + normalisation des citations) → 4/5 avec un meilleur retrieval (en-têtes contextuels).

## 10. Captures d'écran

| | |
|---|---|
| Documents chargés ![](screenshots/01_documents_charges.png) | Texte après preprocessing ![](screenshots/02_texte_pretraite.png) |
| Chunks et métadonnées ![](screenshots/03_chunks_metadonnees.png) | Vecteurs et dimension ![](screenshots/04_vecteurs_dimension.png) |
| Question + Top-k chunks ![](screenshots/05_question_topk_chunks.png) | Réponse + sources ![](screenshots/06_reponse_sources.png) |
| Refus d'une question absente ![](screenshots/08_refus_question_absente.png) | Informations corpus ![](screenshots/09_informations_corpus.png) |

## 11. Limites

- **Petit modèle d'embedding anglophone** : les questions en français nécessitent une traduction
  (un appel LLM supplémentaire) et une requête vague peut manquer le passage le plus pertinent
  (cas de T1).
- **Recherche uniquement vectorielle** : pas de recherche lexicale (BM25) ni de reranking.
- **Seuil de pertinence** : il écarte les questions hors domaine, mais une question du domaine
  dont la réponse est absente (T5) dépend de la règle du prompt.
- **Corpus restreint** (≈ 21 pages) et daté : le whitepaper Ethereum (2014) décrit le Proof of
  Work, abandonné en 2022 ; l'assistant ne connaît que ce que disent les documents.
- **Variabilité du LLM** : deux exécutions de la même question peuvent produire des
  formulations différentes (température 0,1).
- Les pages HTML/Markdown n'ont pas de numéro de page : la section est citée à la place.

Pistes : recherche hybride (vectorielle + BM25) avec reranking (cross-encoder), modèle
d'embedding multilingue, évaluation automatique (RAGAS), corpus plus large et actualisé.

## 12. Sécurité

La clé API Groq est lue depuis `.env` (non versionné, voir `.gitignore`). Aucun secret n'est
présent dans le code ni dans les résultats.
