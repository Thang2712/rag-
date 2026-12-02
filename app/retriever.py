from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from app import config

model = SentenceTransformer(config.EMBEDDING_MODEL)
client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
reranker = CrossEncoder(config.RERANK_MODEL) if config.USE_RERANKER else None


def retrieve(question: str, top_k: int = 4) -> list[dict]:
    """Return the top_k docs: {doc_id, text, score, dense_score}.

    `score` is the signal used for handoff: the reranker score when the
    reranker is on, otherwise the bge-m3 cosine score.
    """
    query_vector = model.encode(question, normalize_embeddings=True).tolist()
    limit = config.RERANK_CANDIDATES if reranker else top_k

    results = client.query_points(
        collection_name=config.COLLECTION_NAME,
        query=query_vector,
        limit=limit,
    ).points

    docs = []
    for p in results:
        docs.append({
            "doc_id": p.payload["doc_id"],
            "text": p.payload["text"],
            "dense_score": p.score,
            "score": p.score,
        })

    if reranker and docs:
        # The cross-encoder reads (question, document) together -> sharper relevance score
        rerank_scores = reranker.predict([(question, d["text"]) for d in docs])
        for d, s in zip(docs, rerank_scores):
            d["score"] = float(s)
        docs.sort(key=lambda d: d["score"], reverse=True)

    return docs[:top_k]


if __name__ == "__main__":
    for r in retrieve("what is the time for breakfast?"):
        print(f"score {r['score']:.3f}   dense {r['dense_score']:.3f}   {r['doc_id']}")
