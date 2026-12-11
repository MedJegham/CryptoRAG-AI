"""CryptoRAG AI - Streamlit interface.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json

import pandas as pd
import pymupdf
import streamlit as st

from src import config
from src.chunker import format_location, split_documents
from src.loader import load_corpus_metadata, load_documents
from src.rag_pipeline import LLMError, answer_question
from src.vector_store import collection_stats, get_collection

st.set_page_config(page_title="CryptoRAG AI", page_icon="⛓️", layout="wide")

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {padding: 1.3rem 1.6rem; border-radius: 16px; margin-bottom: 1rem;
       background: linear-gradient(120deg, rgba(247,147,26,.16), rgba(98,126,234,.18) 45%, rgba(20,241,149,.14));
       border: 1px solid rgba(255,255,255,.08);}
.hero h1 {margin: 0; font-size: 2.3rem; font-weight: 800;
          background: linear-gradient(90deg, #F7931A, #8C7CFF 50%, #14F195);
          -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {margin: .3rem 0 0 0; color: #AEB7CC;}
.badge {display: inline-block; padding: .18rem .65rem; margin: .55rem .35rem 0 0; border-radius: 999px;
        font-size: .78rem; background: rgba(20,241,149,.10); border: 1px solid rgba(20,241,149,.35); color: #9FF5D2;}
.src-card {background: #131B33; border-left: 3px solid #14F195; border-radius: 8px;
           padding: .55rem .8rem; margin: .35rem 0; font-size: .9rem;}
.src-card a {color: #8C7CFF;}
.chunk-meta {font-size: .82rem; color: #9AA4BD;}
.refusal {background: rgba(247,147,26,.10); border-left: 3px solid #F7931A; border-radius: 8px; padding: .7rem .9rem;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def cached_corpus() -> list[dict]:
    return load_corpus_metadata()


@st.cache_data(show_spinner="Chargement et prétraitement des documents…")
def cached_pages() -> list[dict]:
    return load_documents()


@st.cache_data(show_spinner=False)
def cached_chunks() -> list[dict]:
    return split_documents(cached_pages())


@st.cache_data(show_spinner=False)
def cached_pipeline_stats() -> dict:
    path = config.RESULTS_DIR / "pipeline_stats.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def get_index_status() -> tuple[dict | None, str | None]:
    try:
        return collection_stats(), None
    except Exception as exc:  # index absent / empty / corrupted
        return None, str(exc)


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
st.session_state.setdefault("history", [])
st.session_state.setdefault("question_input", "")

index_stats, index_error = get_index_status()
try:
    corpus = cached_corpus()
    corpus_error = None
except Exception as exc:
    corpus, corpus_error = [], str(exc)
api_ready = bool(config.GROQ_API_KEY)

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## ⚙️ Paramètres")
    top_k = st.slider("Top-k (passages récupérés)", 1, 8, config.TOP_K)
    min_similarity = st.slider("Seuil de similarité cosinus", 0.0, 1.0, config.MIN_SIMILARITY, 0.01,
                               help="Si le meilleur passage est sous ce seuil, l'assistant refuse "
                                    "sans appeler le LLM.")
    translate = st.toggle("Traduire la question en anglais pour la recherche", config.TRANSLATE_QUERY,
                          help="Le corpus est en anglais et le modèle d'embedding est anglophone.")
    diagnostic = st.toggle("🔬 Mode diagnostic", True,
                           help="Affiche les chunks récupérés, leurs scores et leurs sources.")
    if st.button("🗑️ Effacer l'historique", width="stretch"):
        st.session_state.history = []
        st.rerun()

    st.markdown("---\n## 📊 État du système")
    st.markdown(f"{'🟢' if index_stats else '🔴'} Index vectoriel : "
                f"{index_stats['vectors'] if index_stats else 'absent'} vecteurs")
    st.markdown(f"{'🟢' if api_ready else '🔴'} Clé API Groq : {'configurée' if api_ready else 'absente'}")
    st.markdown(f"{'🟢' if corpus else '🔴'} Corpus : {len(corpus)} documents")
    st.caption(f"LLM : `{config.GROQ_MODEL}`  \nEmbeddings : `{config.EMBEDDING_MODEL}`")

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
stats = cached_pipeline_stats()
badges = [f"{len(corpus)} documents", f"≈ {stats.get('total_pages', '?')} pages",
          f"{stats.get('total_chunks', '?')} chunks",
          f"{index_stats['vectors'] if index_stats else 0} vecteurs × {index_stats['dimension'] if index_stats else '?'} dim",
          f"Top-k = {top_k}", config.GROQ_MODEL]
st.markdown(f"""
<div class="hero">
  <h1><span style="-webkit-text-fill-color: initial;">⛓️</span> CryptoRAG AI</h1>
  <p>Intelligent Cryptocurrency and Blockchain Document Assistant Using Retrieval-Augmented Generation.<br>
  Posez vos questions sur Bitcoin, Ethereum et Solana : les réponses sont générées
  <b>exclusivement</b> à partir du corpus documentaire, avec leurs sources.</p>
  {''.join(f'<span class="badge">{b}</span>' for b in badges)}
</div>""", unsafe_allow_html=True)

if corpus_error:
    st.error(f"Corpus indisponible : {corpus_error}")
if index_error:
    st.error(f"⚠️ {index_error}")
if not api_ready:
    st.warning("Clé API Groq absente : copiez `.env.example` vers `.env` et renseignez `GROQ_API_KEY`. "
               "La génération de réponses est désactivée.")

tab_chat, tab_pipeline, tab_corpus = st.tabs(["💬 Assistant", "🔬 Pipeline RAG", "📚 Corpus"])


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def render_sources(result: dict) -> None:
    if not result["sources"]:
        return
    st.markdown("**📎 Sources utilisées**")
    for s in result["sources"]:
        st.markdown(f'<div class="src-card"><b>[Source {s["number"]}]</b> {s["document"]} — '
                    f'{s["location"]}<br><a href="{s["url"]}" target="_blank">{s["url"]}</a></div>',
                    unsafe_allow_html=True)


def render_diagnostic(result: dict) -> None:
    label = (f"🔬 Diagnostic — {len(result['chunks'])} passages récupérés "
             f"(meilleure similarité {result['best_similarity']:.3f} / seuil {result['min_similarity']:.2f})")
    with st.expander(label, expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Passages retrouvés", len(result["chunks"]))
        c2.metric("Meilleure similarité", f"{result['best_similarity']:.3f}")
        c3.metric("Temps de réponse", f"{result['latency_s']} s")
        st.markdown(f"**Requête de recherche :** `{result['search_query']}`")
        gate = "✅ franchi" if result["relevant"] else "⛔ non franchi (refus sans appel au LLM)"
        st.markdown(f"**Contrôle de pertinence :** {gate}")
        if result.get("invalid_citations"):
            st.error(f"Citations invalides détectées : {result['invalid_citations']}")
        for c in result["chunks"]:
            m = c["metadata"]
            st.markdown(f"**#{c['rank']} — {m['document']}** · {format_location(m)}  \n"
                        f"<span class='chunk-meta'>chunk_id = <code>{m['chunk_id']}</code> · "
                        f"similarité cosinus = <b>{c['similarity']:.4f}</b> · "
                        f"distance cosinus = {c['distance']:.4f} · source = {m['source']}</span>",
                        unsafe_allow_html=True)
            st.text(c["text"])


def render_exchange(result: dict, show_diagnostic: bool) -> None:
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(result["question"])
    with st.chat_message("assistant", avatar="⛓️"):
        if show_diagnostic:  # pipeline order: retrieved passages, then the answer
            render_diagnostic(result)
        if result["refused"]:
            reason = ("seuil de pertinence non atteint" if result["refusal_reason"] == "threshold"
                      else "le LLM a jugé le contexte insuffisant")
            st.markdown(f'<div class="refusal">🚫 {result["answer"]}<br>'
                        f'<small>Motif : {reason}.</small></div>', unsafe_allow_html=True)
        else:
            st.markdown(result["answer"])
        render_sources(result)


# --------------------------------------------------------------------------- #
# Tab 1 - Assistant
# --------------------------------------------------------------------------- #
EXAMPLES = [
    "Quel problème Bitcoin cherche-t-il à résoudre ?",
    "Quel est le rôle du Proof of Work dans Bitcoin ?",
    "Expliquez comment une transaction Ethereum peut déclencher l'exécution d'un smart contract.",
    "Pourquoi attend-on la finalité d'une transaction sur Solana ?",
]

with tab_chat:
    st.caption("Exemples de questions :")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, width="stretch"):
            st.session_state.question_input = example
            st.rerun()

    with st.form("question_form", clear_on_submit=False):
        question = st.text_area("Votre question", key="question_input", height=90,
                                placeholder="Ex. : Comment fonctionne le Proof of Work ?")
        submitted = st.form_submit_button("🚀 Envoyer", type="primary",
                                          disabled=not (index_stats and api_ready))

    if submitted:
        if not question.strip():
            st.warning("Veuillez saisir une question.")
        else:
            try:
                with st.spinner("Recherche des passages et génération de la réponse…"):
                    result = answer_question(question, top_k=top_k, min_similarity=min_similarity,
                                             translate=translate)
                st.session_state.history.append(result)
            except LLMError as exc:
                st.error(f"Problème d'API Groq : {exc}")
            except RuntimeError as exc:
                st.error(f"Index indisponible : {exc}")
            except Exception as exc:  # never crash the UI
                st.error(f"Erreur inattendue : {exc}")

    if st.session_state.history:
        st.markdown(f"### 🗂️ Historique de la session ({len(st.session_state.history)} échange(s))")
        for i, past in enumerate(reversed(st.session_state.history)):
            render_exchange(past, diagnostic)
            if i < len(st.session_state.history) - 1:
                st.divider()
    else:
        st.info("Aucun échange pour le moment : posez une question ou cliquez sur un exemple.")


# --------------------------------------------------------------------------- #
# Tab 2 - Pipeline explorer (steps 1 to 5)
# --------------------------------------------------------------------------- #
with tab_pipeline:
    try:
        pages = cached_pages()
        chunks = cached_chunks()
    except Exception as exc:
        st.error(f"Documents non disponibles : {exc}")
        pages, chunks = [], []

    if pages:
        st.markdown("### 1️⃣ Documents chargés (`src/loader.py` → `load_documents()`)")
        rows = []
        for d in corpus:
            path = config.DOCUMENTS_DIR / d["file"]
            doc_pages = [p for p in pages if p["doc_id"] == d["id"]]
            rows.append({"Document": d["title"], "Fichier": d["file"], "Format": d["format"],
                         "Pages": d["pages"], "Unités extraites": len(doc_pages),
                         "Caractères": sum(len(p["text"]) for p in doc_pages),
                         "Présent": "✅" if path.exists() else "❌", "URL source": d["source_url"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Document": st.column_config.TextColumn(width="medium"),
            "URL source": st.column_config.LinkColumn(width="medium"),
        })
        st.caption("Unité extraite = une page pour un PDF, une section (titre h2/h3) pour une page HTML/Markdown.")

        st.markdown("### 2️⃣ Texte extrait après preprocessing (`src/preprocessing.py` → `clean_text()`)")
        doc_titles = {d["id"]: d["title"] for d in corpus}
        c1, c2 = st.columns([2, 1])
        doc_id = c1.selectbox("Document", list(doc_titles), format_func=lambda k: doc_titles[k])
        doc_pages = [p for p in pages if p["doc_id"] == doc_id]
        unit = c2.selectbox("Page / section", range(len(doc_pages)),
                            format_func=lambda i: (f"page {doc_pages[i]['page']}" if doc_pages[i]["page"]
                                                   else doc_pages[i]["section"][:60]))
        record = doc_pages[unit]
        left, right = st.columns(2)
        if record["format"] == "PDF":
            with pymupdf.open(config.DOCUMENTS_DIR / next(d["file"] for d in corpus if d["id"] == doc_id)) as pdf:
                raw = pdf[record["page"] - 1].get_text()
            left.markdown("**Texte brut (PyMuPDF `get_text()`)**")
            left.text_area("brut", raw[:2500], height=320, label_visibility="collapsed")
        else:
            left.markdown("**Section extraite**")
            left.json({"document": record["document"], "section": record["section"],
                       "caractères": len(record["text"])})
        right.markdown(f"**Texte nettoyé — {len(record['text'])} caractères**")
        right.text_area("nettoyé", record["text"][:2500], height=320, label_visibility="collapsed")

        st.markdown("### 3️⃣ Chunks et métadonnées (`src/chunker.py` → `split_documents()`)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Nombre total de chunks", len(chunks))
        m2.metric("chunk_size", f"{config.CHUNK_SIZE} car.")
        m3.metric("chunk_overlap", f"{config.CHUNK_OVERLAP} car.")
        m4.metric("Taille moyenne", f"{sum(len(c['text']) for c in chunks) / len(chunks):.0f} car.")
        doc_chunks = [c for c in chunks if c["metadata"]["doc_id"] == doc_id]
        for c in doc_chunks[:2]:
            with st.container(border=True):
                st.markdown(f"**{c['id']}** — {len(c['text'])} caractères")
                st.json(c["metadata"])
                st.text(c["text"])

        st.markdown("### 4️⃣ Embeddings et index vectoriel (`src/embeddings.py`, `src/vector_store.py`)")
        if index_stats:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Vecteurs indexés (ChromaDB)", index_stats["vectors"])
            e2.metric("Dimension des embeddings", index_stats["dimension"])
            e3.metric("Espace de distance", index_stats["space"])
            e4.metric("Type d'index", index_stats["index_type"])
            sample = get_collection().get(ids=[doc_chunks[0]["id"]], include=["embeddings"])
            vector = [round(float(x), 4) for x in sample["embeddings"][0]]
            st.markdown(f"Modèle : `{config.EMBEDDING_MODEL}` — exemple de vecteur "
                        f"(`{doc_chunks[0]['id']}`, 10 premières valeurs sur {len(vector)}) :")
            st.code(str(vector[:10]))
        else:
            st.error(f"Index absent : {index_error}")

# --------------------------------------------------------------------------- #
# Tab 3 - Corpus information
# --------------------------------------------------------------------------- #
with tab_corpus:
    st.markdown("### 📚 Corpus documentaire")
    for d in corpus:
        doc_stats = next((s for s in stats.get("documents", []) if s["id"] == d["id"]), {})
        with st.container(border=True):
            st.markdown(f"**{d['title']}**  \n{d['author']} · `{d['format']}` · "
                        f"{d['pages']} {'pages' if d['format'] == 'PDF' else 'pages équivalentes'} · "
                        f"{doc_stats.get('chunks', '?')} chunks · récupéré le {d['retrieved_at']}  \n"
                        f"{d['description']}  \n🔗 {d['source_url']}")
    st.markdown("### ⚙️ Configuration du pipeline")
    st.table(pd.DataFrame([
        ("Modèle d'embedding", config.EMBEDDING_MODEL),
        ("Dimension", str(index_stats["dimension"] if index_stats else "?")),
        ("Vecteurs indexés", str(index_stats["vectors"] if index_stats else 0)),
        ("Nombre de chunks", str(stats.get("total_chunks", "?"))),
        ("Chunking", f"RecursiveCharacterTextSplitter — {config.CHUNK_SIZE} / {config.CHUNK_OVERLAP} caractères"),
        ("Vector store", f"ChromaDB persistant ({config.CHROMA_DIR.name}/), distance {config.DISTANCE_METRIC}"),
        ("LLM", f"Groq — {config.GROQ_MODEL}"),
    ], columns=["Paramètre", "Valeur"]))
