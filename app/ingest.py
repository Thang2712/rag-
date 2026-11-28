import pathlib 
import uuid 


import frontmatter 
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from app import config 


def load_documents() -> list[dict]:
    "Read all file .md and return a list dict{doc_id, text, metadata}."
    docs = []

    for path in sorted(pathlib.Path(config.KNOWLEDGE_DIR).glob("*.md")): 
        post = frontmatter.load(path)

        doc = {
            "doc_id": post['id'], 
            "text": post.content.strip(),
            "category": post['category'],
            "lang": post['lang'], 
            "updated": str(post['updated'])
        }

        docs.append(doc)
    return docs

def recreation_collection(client: QdrantClient) -> None: 
    if client.collection_exists(collection_name=config.COLLECTION_NAME): 
        client.delete_collection(collection_name=config.COLLECTION_NAME)

    client.create_collection(
        collection_name=config.COLLECTION_NAME,
        vectors_config=VectorParams(size=config.VECTOR_SIZE, distance=Distance.COSINE)
    )



def main() -> None: 
    docs = load_documents() 
    print(f"Loaded {len(docs)} documents")

    model = SentenceTransformer(config.EMBEDDING_MODEL)
    text = [doc["text"] for doc in docs]
    vector = model.encode(text, normalize_embeddings=True)
    print(vector.shape)
    

    client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
    recreation_collection(client)

    points = []
    for doc, vec in zip(docs, vector):
        points.append(PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, doc["doc_id"])),
            vector=vec.tolist(),
            payload=doc
        ))

    client.upsert(collection_name=config.COLLECTION_NAME, points=points)
    
    print(f"Ingested {len(docs)} documents into '{config.COLLECTION_NAME}'")

if __name__ == "__main__": 
    main()

