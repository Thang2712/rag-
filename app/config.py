"""Central settings shared by ingest and retrieval"""

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "kb"

EMBEDDING_MODEL = "BAAI/bge-m3"
VECTOR_SIZE = 1024

KNOWLEDGE_DIR = "data/knowledge"


import os

from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL")

SCORE_THRESHOLD = 0.55