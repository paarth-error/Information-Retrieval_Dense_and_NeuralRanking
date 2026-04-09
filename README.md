# Dense Retrieval & Neural Ranking System

**CSE3707 Information Retrieval | Mid-Semester Project**

Group Members: Nishchay Vashishtha (230737), Paarth (230533), Daksh Nehra (230723)

---

## Overview

This project implements a semantic search system using dense retrieval with Transformer models (BERT). Unlike traditional keyword-based IR systems, this approach encodes queries and documents into dense vector embeddings, enabling semantic matching based on meaning rather than exact word overlap.

## Features (Mid-Semester)

- Dense document indexing using `sentence-transformers` (BERT-based)
- FAISS vector index for fast similarity search
- Streamlit web UI for interactive querying
- Support for MS MARCO dataset (or built-in demo corpus)
- Basic evaluation metrics: Precision@K, Recall@K, Reciprocal Rank

## Left for End-Semester

- Neural re-ranking stage using cross-encoder BERT
- Full evaluation on MS MARCO dev set with Mean Reciprocal Rank (MRR)
- Scaling to 100K+ passages
- Query expansion techniques

---

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Run the Streamlit App

```bash
streamlit run app.py
```

The app will:
1. Load the corpus (demo corpus or your uploaded MS MARCO data)
2. Build a FAISS index (cached after first run)
3. Provide a search interface

### Using MS MARCO Data

1. Download MS MARCO passages: [collection.tsv](https://msmarco.blob.core.windows.net/msmarcoranking/collection.tar.gz)
2. Extract and place `collection.tsv` in the `data/` folder (or upload via the UI)
3. The system will automatically load and index it

---

## Project Structure

```
.
├── app.py              # Streamlit UI
├── indexer.py          # Embedding generation + FAISS index builder
├── retriever.py        # Query encoding + search + evaluation
├── data_loader.py      # MS MARCO data loading
├── config.py           # Configuration constants
├── requirements.txt    # Python dependencies
└── data/               # Corpus files (user-provided)
```

---

## How It Works

1. **Dense Indexing** — Documents are encoded into 384-dimensional vectors using `all-MiniLM-L6-v2`
2. **Query Representation** — User queries are encoded into the same vector space
3. **Semantic Search** — FAISS finds the K nearest neighbors using cosine similarity
4. **Ranking** — Results are ranked by similarity score

---

## Evaluation

To evaluate retrieval quality:
1. Enter a query
2. In the sidebar, input known relevant doc IDs (comma-separated)
3. The system computes:
   - **Precision@K** — Fraction of retrieved docs that are relevant
   - **Recall@K** — Fraction of relevant docs that were retrieved
   - **Reciprocal Rank** — 1 / rank of first relevant result

---

## Technologies

- **Transformers:** `sentence-transformers` (BERT-based bi-encoder)
- **Vector Search:** FAISS (Facebook AI Similarity Search)
- **UI:** Streamlit
- **Dataset:** MS MARCO (Microsoft Machine Reading Comprehension)

---

## References

- [MS MARCO Dataset](https://microsoft.github.io/msmarco/)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
