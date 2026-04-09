"""
data_loader.py
Handles loading MS MARCO data or falling back to a built-in demo corpus.
MS MARCO format expected: TSV with columns (id, text) for passages.
"""

import os
import pandas as pd
from config import DATA_DIR, CORPUS_PATH

# ── Built-in demo corpus (used when no MS MARCO data is present) ──────────────
DEMO_CORPUS = [
    {"doc_id": "D001", "text": "Information Retrieval is the activity of obtaining information resources relevant to an information need from a collection of resources."},
    {"doc_id": "D002", "text": "A transformer is a deep learning architecture based on the multi-head attention mechanism, proposed in the 2017 paper 'Attention Is All You Need'."},
    {"doc_id": "D003", "text": "Dense retrieval uses neural networks to embed queries and documents into a high-dimensional vector space, capturing semantic meaning beyond exact keywords."},
    {"doc_id": "D004", "text": "FAISS (Facebook AI Similarity Search) is a library for efficient similarity search and clustering of dense vectors at scale."},
    {"doc_id": "D005", "text": "Mean Reciprocal Rank (MRR) evaluates ranked retrieval results by averaging the reciprocal of the rank of the first relevant document."},
    {"doc_id": "D006", "text": "BERT (Bidirectional Encoder Representations from Transformers) is a pre-trained language model that achieves state-of-the-art results on many NLP tasks."},
    {"doc_id": "D007", "text": "The MS MARCO dataset contains real-world queries from Bing search logs paired with human-annotated relevant passages from web documents."},
    {"doc_id": "D008", "text": "Precision measures the fraction of retrieved documents that are relevant, while Recall measures the fraction of relevant documents that are retrieved."},
    {"doc_id": "D009", "text": "Cosine similarity measures the cosine of the angle between two vectors, commonly used to compare document and query embeddings."},
    {"doc_id": "D010", "text": "Inverted index is a data structure used in traditional IR systems that maps terms to the documents containing them, enabling fast keyword lookup."},
    {"doc_id": "D011", "text": "Semantic search understands the intent and contextual meaning of a query rather than just matching keywords, improving retrieval quality."},
    {"doc_id": "D012", "text": "Sentence transformers fine-tune BERT-like models to produce semantically meaningful sentence embeddings suitable for semantic similarity tasks."},
    {"doc_id": "D013", "text": "Vector databases like Pinecone, Weaviate, and Milvus are purpose-built for storing and querying high-dimensional embedding vectors efficiently."},
    {"doc_id": "D014", "text": "BM25 is a probabilistic ranking function used in traditional IR that extends TF-IDF with document length normalization and term saturation."},
    {"doc_id": "D015", "text": "Neural re-ranking uses a cross-encoder model to re-score an initial set of candidate documents retrieved by a faster first-stage retriever."},
    {"doc_id": "D016", "text": "The Python programming language is widely used for artificial intelligence, machine learning, data science, and backend web development."},
    {"doc_id": "D017", "text": "Query expansion improves retrieval by adding synonyms or related terms to the original query to increase recall."},
    {"doc_id": "D018", "text": "Approximate Nearest Neighbor (ANN) search algorithms like HNSW and IVF allow fast retrieval from millions of vectors with minimal accuracy loss."},
    {"doc_id": "D019", "text": "The F1 score is the harmonic mean of precision and recall, providing a single metric that balances both retrieval quality aspects."},
    {"doc_id": "D020", "text": "Bi-encoder models encode queries and documents independently, making them suitable for large-scale retrieval where speed is critical."},
]


def load_corpus(path: str = CORPUS_PATH, max_docs: int = None) -> pd.DataFrame:
    """
    Load corpus from a CSV/TSV file or fall back to the demo corpus.
    Expected columns: doc_id, text
    MS MARCO TSV format (no header): pid\tpassage
    """
    if os.path.exists(path):
        ext = os.path.splitext(path)[1].lower()
        if ext in (".tsv", ".txt"):
            df = pd.read_csv(path, sep="\t", header=None, names=["doc_id", "text"])
        else:
            df = pd.read_csv(path)

        # Normalise column names
        df.columns = [c.lower().strip() for c in df.columns]
        if "passage" in df.columns and "text" not in df.columns:
            df.rename(columns={"passage": "text"}, inplace=True)
        if "pid" in df.columns and "doc_id" not in df.columns:
            df.rename(columns={"pid": "doc_id"}, inplace=True)

        df = df[["doc_id", "text"]].dropna()
        if max_docs:
            df = df.head(max_docs)
        print(f"[DataLoader] Loaded {len(df)} documents from '{path}'")
        return df.reset_index(drop=True)

    # Fallback: demo corpus
    print("[DataLoader] No corpus file found — using built-in demo corpus.")
    df = pd.DataFrame(DEMO_CORPUS)
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(CORPUS_PATH, index=False)
    return df


def load_queries(path: str = None) -> pd.DataFrame:
    """
    Load evaluation queries from CSV/TSV.
    Expected columns: qid, query
    Returns None if file not found.
    """
    if path and os.path.exists(path):
        ext = os.path.splitext(path)[1].lower()
        sep = "\t" if ext in (".tsv", ".txt") else ","
        df = pd.read_csv(path, sep=sep, header=None, names=["qid", "query"])
        print(f"[DataLoader] Loaded {len(df)} queries from '{path}'")
        return df
    return None
