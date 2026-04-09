import os

# Model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast BERT-based sentence transformer

# Paths
DATA_DIR = "data"
INDEX_PATH = "faiss_index.bin"
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.csv")
QUERIES_PATH = os.path.join(DATA_DIR, "queries.csv")

# MS MARCO download URLs (small dev set)
MSMARCO_PASSAGES_URL = "https://msmarco.blob.core.windows.net/msmarcoranking/collection.tar.gz"

# Retrieval
TOP_K_DEFAULT = 5
BATCH_SIZE = 64  # for encoding large corpora in batches

# Similarity metric: "cosine" or "l2"
SIMILARITY = "cosine"
