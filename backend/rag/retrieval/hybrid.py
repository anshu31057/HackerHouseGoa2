import time
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor

from backend.rag.retrieval.bm25 import BM25Retriever
from backend.rag.retrieval.vector_search import VectorRetriever


class HybridRetriever:
    """
    Parallel Hybrid Retriever:
    BM25 + FAISS Dense Retrieval + RRF Fusion.

    One search() call performs the complete retrieval pipeline
    and returns real stage timings.
    """

    def __init__(self, rrf_k: int = 60):
        self.bm25 = BM25Retriever()
        self.vector_search = VectorRetriever()

        self.rrf_k = rrf_k
        self.chunks: List[Dict[str, Any]] = []

        self._executor = ThreadPoolExecutor(
            max_workers=2
        )

    def index(
        self,
        chunks: List[Dict[str, Any]]
    ):
        self.chunks = chunks

        if not chunks:
            return

        # Build/load both indexes.
        self.bm25.index(chunks)
        self.vector_search.index(chunks)

    def warmup(self):
        """
        Warm up embedding model and vector search.
        """
        self.vector_search.warmup()

    def search(
        self,
        query: str,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:

        if not self.chunks:
            return []

        # -------------------------------------------------
        # Candidate count
        # -------------------------------------------------

        candidate_k = max(
            top_k * 2,
            6
        )

        # -------------------------------------------------
        # Run BM25 + FAISS in parallel
        # -------------------------------------------------

        retrieval_start = time.perf_counter()

        bm25_start = time.perf_counter()

        vector_start = time.perf_counter()

        f_bm25 = self._executor.submit(
            self.bm25.search,
            query,
            candidate_k
        )

        f_vector = self._executor.submit(
            self.vector_search.search,
            query,
            candidate_k
        )

        bm25_results = f_bm25.result()
        vector_results = f_vector.result()

        retrieval_elapsed = (
            time.perf_counter()
            - retrieval_start
        ) * 1000.0

        # -------------------------------------------------
        # IMPORTANT
        #
        # Because BM25 and FAISS run concurrently,
        # their individual wall-clock timings cannot be
        # obtained by simply timing result() calls.
        #
        # Use the internal measured durations returned
        # by retrievers when available.
        #
        # For now, retrieval_elapsed represents the real
        # parallel retrieval wall time.
        # -------------------------------------------------

        dense_ms = getattr(
            self.vector_search,
            "last_search_ms",
            retrieval_elapsed
        )

        bm25_ms = getattr(
            self.bm25,
            "last_search_ms",
            retrieval_elapsed
        )

        # -------------------------------------------------
        # RRF FUSION
        # -------------------------------------------------

        rrf_start = time.perf_counter()

        candidates: Dict[
            str,
            Dict[str, Any]
        ] = {}

        # BM25 ranking
        for rank, result in enumerate(
            bm25_results
        ):

            chunk_id = result["chunk_id"]

            if chunk_id not in candidates:
                candidates[chunk_id] = dict(result)

                candidates[chunk_id][
                    "similarity_score"
                ] = 0.0

                candidates[chunk_id][
                    "rrf_score"
                ] = 0.0

            candidates[chunk_id][
                "bm25_score"
            ] = result.get(
                "bm25_score",
                0.0
            )

            candidates[chunk_id][
                "rrf_score"
            ] += (
                1.0
                / (
                    self.rrf_k
                    + rank
                    + 1
                )
            )

        # FAISS ranking
        for rank, result in enumerate(
            vector_results
        ):

            chunk_id = result["chunk_id"]

            if chunk_id not in candidates:
                candidates[chunk_id] = dict(result)

                candidates[chunk_id][
                    "bm25_score"
                ] = 0.0

                candidates[chunk_id][
                    "rrf_score"
                ] = 0.0

            candidates[chunk_id][
                "similarity_score"
            ] = result.get(
                "similarity_score",
                0.0
            )

            candidates[chunk_id][
                "rrf_score"
            ] += (
                1.0
                / (
                    self.rrf_k
                    + rank
                    + 1
                )
            )

        # -------------------------------------------------
        # Combined score
        # -------------------------------------------------

        results = list(
            candidates.values()
        )

        for result in results:

            result[
                "combined_score"
            ] = round(
                result.get(
                    "rrf_score",
                    0.0
                ) * 10.0,
                4
            )

        results.sort(
            key=lambda item:
                item.get(
                    "combined_score",
                    0.0
                ),
            reverse=True
        )

        rrf_ms = (
            time.perf_counter()
            - rrf_start
        ) * 1000.0

        # -------------------------------------------------
        # Telemetry
        # -------------------------------------------------

        self.last_timings = {
            "dense_retrieval": round(
                float(dense_ms),
                2
            ),

            "bm25_retrieval": round(
                float(bm25_ms),
                2
            ),

            "parallel_retrieval": round(
                float(retrieval_elapsed),
                2
            ),

            "hybrid_retrieval": round(
                float(rrf_ms),
                2
            ),

            "total_retrieval": round(
                float(
                    retrieval_elapsed
                    + rrf_ms
                ),
                2
            )
        }

        return results[:top_k]

    def get_timings(self) -> Dict[str, float]:
        """
        Return timings from the most recent search.
        """
        return getattr(
            self,
            "last_timings",
            {
                "dense_retrieval": 0.0,
                "bm25_retrieval": 0.0,
                "parallel_retrieval": 0.0,
                "hybrid_retrieval": 0.0,
                "total_retrieval": 0.0,
            }
        )