from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


from app import config

model = SentenceTransformer(config.EMBEDDING_MODEL)
client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)

def retrieve(question: str, top_k: int = 4) ->list[dict]: 
    query_vector = model.encode(question, normalize_embeddings=True).tolist()

    results = client.query_points(
        collection_name=config.COLLECTION_NAME, 
        query=query_vector,
        limit=top_k
    ).points 

    docs = []
    for p in results: 
        docs.append({
            "doc_id": p.payload["doc_id"],
            "text": p.payload["text"],
            "score": p.score,
        })
    return docs

if __name__ == "__main__":
    for r in retrieve("what is the time for breakfast?"): 
        print(f"{r['score']:.3f}    {r['doc_id']}")