"""
retriever.py
Encodes a query and retrieves top-K documents from the FAISS index.
Also computes basic IR evaluation metrics (Precision@K, Recall@K, MRR).
"""

import numpy as np
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from config import TOP_K_DEFAULT, SIMILARITY


# ── Core retrieval ─────────────────────────────────────────────────────────────

def retrieve(query: str, index, doc_ids: list, df: pd.DataFrame,
             model: SentenceTransformer, top_k: int = TOP_K_DEFAULT) -> pd.DataFrame:
    """
    Encode query → search FAISS index → return ranked results DataFrame.

    Returns a DataFrame with columns: rank, doc_id, score, text
    """
    query_vec = model.encode([query], convert_to_numpy=True)

    if SIMILARITY == "cosine":
        faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, top_k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
        if idx == -1:
            continue
        results.append({
            "rank": rank,
            "doc_id": doc_ids[idx],
            "score": float(score),
            "text": df.iloc[idx]["text"],
        })

    return pd.DataFrame(results)


# ── Evaluation metrics ─────────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    """Fraction of top-K retrieved docs that are relevant."""
    top_k = retrieved_ids[:k]
    hits = sum(1 for d in top_k if d in relevant_ids)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    """Fraction of all relevant docs found in top-K."""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for d in top_k if d in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list, relevant_ids: set) -> float:
    """Reciprocal rank of the first relevant document in the list."""
    for i, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / i
    return 0.0


def evaluate(results_df: pd.DataFrame, relevant_ids: set, k: int = TOP_K_DEFAULT) -> dict:
    """
    Compute P@K, R@K, and RR for a single query result.
    relevant_ids: set of doc_ids known to be relevant for this query.
    """
    retrieved = results_df["doc_id"].tolist()
    return {
        f"Precision@{k}": round(precision_at_k(retrieved, relevant_ids, k), 4),
        f"Recall@{k}": round(recall_at_k(retrieved, relevant_ids, k), 4),
        "Reciprocal Rank (RR)": round(reciprocal_rank(retrieved, relevant_ids), 4),
    }
