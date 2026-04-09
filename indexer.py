"""
indexer.py
Encodes the corpus into dense vectors and builds a FAISS index.
Supports both L2 and cosine (inner product on normalized vectors) similarity.
"""

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, INDEX_PATH, BATCH_SIZE, SIMILARITY


def build_index(df, force_rebuild: bool = False):
    """
    Encode all documents and build a FAISS index.
    Saves index + doc_ids to disk for reuse.

    Returns:
        index       – FAISS index
        doc_ids     – list of doc_id values aligned with index rows
        model       – loaded SentenceTransformer
    """
    meta_path = INDEX_PATH + ".meta"

    # ── Load from disk if already built ──────────────────────────────────────
    if not force_rebuild and os.path.exists(INDEX_PATH) and os.path.exists(meta_path):
        print("[Indexer] Loading existing FAISS index from disk...")
        index = faiss.read_index(INDEX_PATH)
        with open(meta_path, "rb") as f:
            doc_ids = pickle.load(f)
        model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"[Indexer] Index loaded — {index.ntotal} vectors, dim={index.d}")
        return index, doc_ids, model

    # ── Build fresh index ─────────────────────────────────────────────────────
    print(f"[Indexer] Loading model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = df["text"].tolist()
    doc_ids = df["doc_id"].tolist()

    print(f"[Indexer] Encoding {len(texts)} documents (batch_size={BATCH_SIZE})...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    dim = embeddings.shape[1]

    if SIMILARITY == "cosine":
        # Normalize → use inner product (equivalent to cosine similarity)
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.IndexFlatL2(dim)

    index.add(embeddings)

    # Persist
    faiss.write_index(index, INDEX_PATH)
    with open(meta_path, "wb") as f:
        pickle.dump(doc_ids, f)

    print(f"[Indexer] Index built — {index.ntotal} vectors, dim={dim}")
    return index, doc_ids, model


def get_embedding_dim(model: SentenceTransformer) -> int:
    return model.get_sentence_embedding_dimension()
