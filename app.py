"""
app.py  –  Dense Retrieval & Neural Ranking System
CSE3707 Information Retrieval | Mid-Semester Demo
"""

import streamlit as st
import pandas as pd
import time

from data_loader import load_corpus
from indexer import build_index
from retriever import retrieve, evaluate
from config import TOP_K_DEFAULT, CORPUS_PATH

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dense IR System",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Dense Retrieval & Neural Ranking System")
st.caption("CSE3707 Information Retrieval  |  Transformer-based Semantic Search using MS MARCO")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    top_k = st.slider("Top-K results", min_value=1, max_value=20, value=TOP_K_DEFAULT)

    st.markdown("---")
    st.subheader("📂 Corpus")
    uploaded = st.file_uploader(
        "Upload MS MARCO corpus (CSV/TSV)",
        type=["csv", "tsv", "txt"],
        help="Expected columns: doc_id, text  (or MS MARCO TSV: pid\\tpassage)",
    )
    if uploaded:
        import os
        os.makedirs("data", exist_ok=True)
        with open(CORPUS_PATH, "wb") as f:
            f.write(uploaded.read())
        st.success("Corpus uploaded. Rebuilding index...")
        # Clear cached resources so index rebuilds
        st.cache_resource.clear()

    st.markdown("---")
    st.subheader("📊 Evaluation (optional)")
    relevant_input = st.text_area(
        "Relevant doc IDs for last query",
        placeholder="e.g. D003, D005, D012",
        help="Comma-separated doc_ids to compute P@K, R@K, MRR",
    )

    st.markdown("---")
    st.markdown("**Model:** `all-MiniLM-L6-v2`")
    st.markdown("**Index:** FAISS (cosine similarity)")
    st.markdown("**Dataset:** MS MARCO subset")

# ── Load resources (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model & building index...")
def load_resources():
    df = load_corpus()
    index, doc_ids, model = build_index(df)
    return df, index, doc_ids, model

df, index, doc_ids, model = load_resources()

# ── Corpus preview ─────────────────────────────────────────────────────────────
with st.expander(f"📄 Corpus Preview  ({len(df)} documents)", expanded=False):
    st.dataframe(df, use_container_width=True)

# ── Search bar ─────────────────────────────────────────────────────────────────
st.markdown("### Enter your query")
query = st.text_input(
    label="Query",
    placeholder="e.g. How are retrieval systems evaluated?",
    label_visibility="collapsed",
)

search_btn = st.button("🔍 Search", type="primary")

# ── Results ────────────────────────────────────────────────────────────────────
if search_btn and query.strip():
    with st.spinner("Encoding query and searching..."):
        t0 = time.time()
        results = retrieve(query, index, doc_ids, df, model, top_k=top_k)
        elapsed = time.time() - t0

    st.success(f"Retrieved {len(results)} results in **{elapsed*1000:.1f} ms**")

    # Results table
    st.markdown("#### 📈 Ranked Results")
    for _, row in results.iterrows():
        with st.container():
            col1, col2 = st.columns([1, 9])
            with col1:
                st.metric(label="Rank", value=f"#{int(row['rank'])}")
                st.caption(f"Score: {row['score']:.4f}")
                st.caption(f"ID: {row['doc_id']}")
            with col2:
                st.info(row["text"])
        st.divider()

    # ── Evaluation metrics ─────────────────────────────────────────────────────
    if relevant_input.strip():
        relevant_ids = {r.strip() for r in relevant_input.split(",") if r.strip()}
        metrics = evaluate(results, relevant_ids, k=top_k)

        st.markdown("#### 🧮 Evaluation Metrics")
        cols = st.columns(len(metrics))
        for col, (metric, value) in zip(cols, metrics.items()):
            col.metric(label=metric, value=value)

elif search_btn:
    st.warning("Please enter a query.")

# ── How it works ───────────────────────────────────────────────────────────────
with st.expander("ℹ️ How this system works"):
    st.markdown("""
**Pipeline Overview:**

1. **Corpus Indexing** — Each document is encoded into a dense vector using `all-MiniLM-L6-v2` (a BERT-based sentence transformer). Vectors are stored in a FAISS index for fast similarity search.

2. **Query Representation** — The user's query is encoded into the same vector space using the same model.

3. **Dense Retrieval** — FAISS performs an approximate nearest-neighbor search using cosine similarity to find the most semantically relevant documents.

4. **Ranking** — Results are ranked by similarity score (higher = more relevant).

5. **Evaluation** *(optional)* — If you provide known relevant doc IDs, the system computes:
   - **Precision@K** — What fraction of retrieved docs are relevant?
   - **Recall@K** — What fraction of all relevant docs were found?
   - **Reciprocal Rank (RR)** — How high is the first relevant result ranked?

> **Left for End-Semester:** Neural Re-Ranking with a cross-encoder BERT model, full MRR evaluation over the complete MS MARCO dev set, and scaling to 100K+ passages.
    """)
