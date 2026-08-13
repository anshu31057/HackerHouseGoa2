from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor
from backend.rag.retrieval.bm25 import BM25Retriever
from backend.rag.retrieval.vector_search import VectorRetriever

class HybridRetriever:
    """Parallel Hybrid Retriever fusing BM25 keyword search & FAISS Vector search via RRF."""

    def __init__(self, rrf_k: int = 60):
        self.bm25 = BM25Retriever()
        self.vector_search = VectorRetriever()
        self.rrf_k = rrf_k
        self.chunks = []
        self._executor = ThreadPoolExecutor(max_workers=2)

    def index(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        self.bm25.index(chunks)
        self.vector_search.index(chunks)

    def warmup(self):
        """Warm up embedding models and FAISS threadpool."""
        self.vector_search.warmup()

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []

        # Execute FAISS dense search and BM25 sparse search concurrently
        candidate_k = top_k * 2
        f_bm25 = self._executor.submit(self.bm25.search, query, candidate_k)
        f_vector = self._executor.submit(self.vector_search.search, query, candidate_k)

        bm25_results = f_bm25.result()
        vector_results = f_vector.result()

        # Build candidate pool with Reciprocal Rank Fusion (RRF)
        candidates: Dict[str, Dict[str, Any]] = {}

        for rank, res in enumerate(bm25_results):
            cid = res["chunk_id"]
            if cid not in candidates:
                candidates[cid] = dict(res)
                candidates[cid]["similarity_score"] = 0.0
                candidates[cid]["rrf_score"] = 0.0

            candidates[cid]["bm25_score"] = res.get("bm25_score", 0.0)
            candidates[cid]["rrf_score"] += 1.0 / (self.rrf_k + rank + 1)

        for rank, res in enumerate(vector_results):
            cid = res["chunk_id"]
            if cid not in candidates:
                candidates[cid] = dict(res)
                candidates[cid]["bm25_score"] = 0.0
                candidates[cid]["rrf_score"] = 0.0

            candidates[cid]["similarity_score"] = res.get("similarity_score", 0.0)
            candidates[cid]["rrf_score"] += 1.0 / (self.rrf_k + rank + 1)

        # Normalize and calculate combined score
        results = list(candidates.values())
        for c in results:
            c["combined_score"] = round(c["rrf_score"] * 10.0, 4)

        results.sort(key=lambda x: x["combined_score"], reverse=True)
        return results[:top_k]
