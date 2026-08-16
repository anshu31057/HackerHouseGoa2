import json
import os
import time

from backend.rag.retrieval.vector_search import VectorRetriever
from backend.rag.retrieval.bm25 import BM25Retriever

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FILE = os.path.join(ROOT, "data", "chunks_all.json")

INDEX_DIR = os.path.join(ROOT, "indexes")


def main():

    print("=" * 70)
    print("HACKER HOUSE GOA — INDEX BUILDER")
    print("=" * 70)

    # --------------------------------------------------
    # Load chunks
    # --------------------------------------------------

    print("\nLoading dataset...")

    with open(DATA_FILE, "r", encoding="utf-8") as f:

        chunks = json.load(f)

    print(f"Loaded {len(chunks):,} chunks")

    if not chunks:
        raise RuntimeError("No chunks found.")

    # --------------------------------------------------
    # Language statistics
    # --------------------------------------------------

    languages = {}

    for chunk in chunks:

        language = chunk.get("metadata", {}).get("language", "unknown")

        languages[language] = languages.get(language, 0) + 1

    print("\nLanguages:")

    for language, count in languages.items():

        print(f"  {language}: {count:,}")

    # --------------------------------------------------
    # Create index directory
    # --------------------------------------------------

    os.makedirs(INDEX_DIR, exist_ok=True)

    # --------------------------------------------------
    # FAISS HNSW
    # --------------------------------------------------

    print("\n" + "-" * 70)
    print("BUILDING FAISS HNSW")
    print("-" * 70)

    vector_start = time.perf_counter()

    vector = VectorRetriever(dimension=384)

    vector.index(chunks)

    vector_time = time.perf_counter() - vector_start

    print(f"\nFAISS build time: " f"{vector_time:.2f}s")

    if vector.index_faiss:

        print(f"Vectors: " f"{vector.index_faiss.ntotal:,}")

        print(f"Dimension: " f"{vector.index_faiss.d}")

        print(f"Index type: " f"{type(vector.index_faiss).__name__}")

    # --------------------------------------------------
    # BM25
    # --------------------------------------------------

    print("\n" + "-" * 70)
    print("BUILDING BM25")
    print("-" * 70)

    bm25_start = time.perf_counter()

    bm25 = BM25Retriever()

    bm25.index(chunks)

    bm25_time = time.perf_counter() - bm25_start

    print(f"\nBM25 build time: " f"{bm25_time:.2f}s")

    # --------------------------------------------------
    # Save metadata
    # --------------------------------------------------

    metadata = {
        "dataset": "ai4bharat/MSMARCO-XI",
        "total_chunks": len(chunks),
        "languages": languages,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dimension": 384,
        "vector_index": "FAISS HNSW",
        "hnsw_M": 32,
        "hnsw_efConstruction": 80,
        "hnsw_efSearch": 32,
        "bm25": True,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    metadata_file = os.path.join(INDEX_DIR, "index_metadata.json")

    with open(metadata_file, "w", encoding="utf-8") as f:

        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # --------------------------------------------------
    # Final
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("INDEX BUILD COMPLETE")
    print("=" * 70)

    print(f"Chunks      : {len(chunks):,}")

    print(f"Languages   : {languages}")

    print(f"Vector      : FAISS HNSW 384-d")

    print(f"BM25        : READY")

    print(f"Metadata    : {metadata_file}")

    print("=" * 70)


if __name__ == "__main__":
    main()
