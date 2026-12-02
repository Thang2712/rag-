"""Central settings shared by ingest and retrieval"""

import os

from dotenv import load_dotenv

load_dotenv()

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "kb"

EMBEDDING_MODEL = "BAAI/bge-m3"
VECTOR_SIZE = 1024

KNOWLEDGE_DIR = "data/knowledge"

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL")

# --- Reranker ---------------------------------------------------------------
# Turn off for comparison:  USE_RERANKER=0 python -m scripts.run_evals
USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_CANDIDATES = 10   # dense search returns this many, reranker keeps top_k

# --- Handoff thresholds -----------------------------------------------------
# Each signal has its own scale, so each needs its own threshold.
DENSE_THRESHOLD = 0.52    # cosine score of bge-m3, chosen by sweep (handoff 90%)
RERANK_THRESHOLD = 0.002   # chosen by sweep_v3 (handoff 99%, missed=1, wrong=0)

SCORE_THRESHOLD = RERANK_THRESHOLD if USE_RERANKER else DENSE_THRESHOLD
