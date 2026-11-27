"""Quick retrieval test: no Qdrant, no LLM. Embeds all knowledge files in memory
and shows which files match your question, with similarity scores.

Usage:
    python scripts/try_search.py
    python scripts/try_search.py --model intfloat/multilingual-e5-small   # smaller, faster
"""

import argparse
import pathlib

import frontmatter
from sentence_transformers import SentenceTransformer

KNOWLEDGE_DIR = pathlib.Path("data/knowledge")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()

    docs = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        post = frontmatter.load(path)
        docs.append((post.get("id", path.stem), post.content.strip()))
    print(f"Loaded {len(docs)} files. Loading model {args.model} ...")

    model = SentenceTransformer(args.model)
    doc_vecs = model.encode([text for _, text in docs], normalize_embeddings=True)
    print("Ready. Type a question (empty line to quit).\n")

    while True:
        question = input("Q: ").strip()
        if not question:
            break
        q_vec = model.encode(question, normalize_embeddings=True)
        scores = doc_vecs @ q_vec  # cosine similarity, since vectors are normalized
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        for score, (doc_id, text) in ranked[: args.top]:
            first_line = text.splitlines()[0] if text else ""
            print(f"  {score:.3f}  {doc_id:<30} {first_line}")
        print()


if __name__ == "__main__":
    main()
