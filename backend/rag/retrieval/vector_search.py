import os
import time
import numpy as np
import faiss
from typing import List, Dict, Any, Optional
from fastembed import TextEmbedding


class VectorRetriever:
    """
    FAISS HNSW Dense Vector Retriever.

    Model:
        BAAI/bge-small-en-v1.5

    Embedding dimension:
        384

    Similarity:
        Cosine similarity via normalized Inner Product
    """

    _model: Optional[TextEmbedding] = None
    _query_cache: Dict[str, np.ndarray] = {}
    _cache_max_size: int = 512

    def __init__(
        self,
        dimension: int = 384
    ):
        self.chunks: List[
            Dict[str, Any]
        ] = []

        self.index_faiss = None

        self.dimension = dimension

        # Last search telemetry
        self.last_search_ms = 0.0

    # =====================================================
    # MODEL
    # =====================================================

    @classmethod
    def get_model(cls) -> TextEmbedding:

        if cls._model is None:

            print(
                "[VectorRetriever] "
                "Loading BGE-small 384-d model..."
            )

            cls._model = TextEmbedding(
                model_name="BAAI/bge-small-en-v1.5"
            )

            # Warm-up
            list(
                cls._model.embed(
                    [
                        "warmup query"
                    ]
                )
            )

            print(
                "[VectorRetriever] "
                "Embedding model ready."
            )

        return cls._model

    # =====================================================
    # QUERY EMBEDDING CACHE
    # =====================================================

    @classmethod
    def get_cached_embedding(
        cls,
        query: str
    ) -> np.ndarray:

        q_clean = (
            query
            .strip()
            .lower()
        )

        if q_clean in cls._query_cache:

            return cls._query_cache[
                q_clean
            ]

        model = cls.get_model()

        embeddings = list(
            model.embed(
                [query]
            )
        )

        emb = np.array(
            embeddings[0],
            dtype=np.float32
        )

        # Normalize for cosine similarity
        norm = np.linalg.norm(emb)

        if norm > 0:

            emb = (
                emb / norm
            )

        # Keep cache bounded
        if (
            len(cls._query_cache)
            >= cls._cache_max_size
        ):

            cls._query_cache.pop(
                next(
                    iter(
                        cls._query_cache
                    )
                )
            )

        cls._query_cache[
            q_clean
        ] = emb

        return emb

    # =====================================================
    # INDEX
    # =====================================================

    def index(
        self,
        chunks: List[
            Dict[str, Any]
        ],
        embeddings: Optional[
            np.ndarray
        ] = None
    ):

        self.chunks = chunks

        if not chunks:

            print(
                "[VectorRetriever] "
                "No chunks supplied."
            )

            return

        root_dir = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                ".."
            )
        )

        index_dir = os.path.join(
            root_dir,
            "indexes"
        )

        faiss_path = os.path.join(
            index_dir,
            "faiss.index"
        )

        emb_path = os.path.join(
            index_dir,
            "embeddings.npy"
        )

        os.makedirs(
            index_dir,
            exist_ok=True
        )

        # =================================================
        # LOAD EXISTING INDEX
        # =================================================

        if (
            embeddings is None
            and os.path.exists(
                faiss_path
            )
        ):

            try:

                loaded_index = (
                    faiss.read_index(
                        faiss_path
                    )
                )

                # IMPORTANT:
                # Do not silently use an old
                # index with different chunk count.

                if (
                    loaded_index.ntotal
                    == len(chunks)
                    and
                    loaded_index.d
                    == self.dimension
                ):

                    self.index_faiss = (
                        loaded_index
                    )

                    print(
                        "[VectorRetriever] "
                        f"Loaded FAISS HNSW index "
                        f"({loaded_index.ntotal} vectors)"
                    )

                    return

                print(
                    "[VectorRetriever] "
                    "Existing FAISS index does not "
                    "match current chunk count. "
                    "Rebuilding..."
                )

            except Exception as e:

                print(
                    "[VectorRetriever] "
                    f"Could not load FAISS index: {e}"
                )

        # =================================================
        # LOAD PRECOMPUTED EMBEDDINGS
        # =================================================

        if (
            embeddings is None
            and os.path.exists(
                emb_path
            )
        ):

            try:

                loaded_embeddings = (
                    np.load(
                        emb_path,
                        mmap_mode="r"
                    )
                )

                if (
                    loaded_embeddings.shape[0]
                    == len(chunks)
                    and
                    loaded_embeddings.shape[1]
                    == self.dimension
                ):

                    embeddings = (
                        np.asarray(
                            loaded_embeddings,
                            dtype=np.float32
                        )
                    )

                    print(
                        "[VectorRetriever] "
                        "Loaded matching embeddings."
                    )

                else:

                    print(
                        "[VectorRetriever] "
                        "Existing embeddings do not "
                        "match current chunks. "
                        "Recomputing..."
                    )

            except Exception as e:

                print(
                    "[VectorRetriever] "
                    f"Could not load embeddings: {e}"
                )

        # =================================================
        # COMPUTE EMBEDDINGS
        # =================================================

        if embeddings is None:

            print(
                "[VectorRetriever] "
                f"Computing embeddings for "
                f"{len(chunks):,} chunks..."
            )

            model = self.get_model()

            texts = [
                chunk["text"]
                for chunk in chunks
            ]

            raw_embeddings = []

            batch_size = 64

            for start in range(
                0,
                len(texts),
                batch_size
            ):

                batch = texts[
                    start:
                    start + batch_size
                ]

                batch_embeddings = list(
                    model.embed(
                        batch,
                        batch_size=batch_size
                    )
                )

                raw_embeddings.extend(
                    batch_embeddings
                )

                print(
                    "[VectorRetriever] "
                    f"Embedded "
                    f"{min(start + batch_size, len(texts)):,}"
                    f"/{len(texts):,}"
                )

            embeddings = np.asarray(
                raw_embeddings,
                dtype=np.float32
            )

            # Normalize
            norms = np.linalg.norm(
                embeddings,
                axis=1,
                keepdims=True
            )

            norms[
                norms == 0
            ] = 1.0

            embeddings = (
                embeddings / norms
            )

            np.save(
                emb_path,
                embeddings
            )

            print(
                "[VectorRetriever] "
                "Saved embeddings.npy"
            )

        # =================================================
        # VERIFY DIMENSION
        # =================================================

        if embeddings.ndim != 2:

            raise ValueError(
                "Embeddings must be 2-dimensional."
            )

        if (
            embeddings.shape[0]
            != len(chunks)
        ):

            raise ValueError(
                "Embedding count does not "
                "match chunk count."
            )

        self.dimension = (
            embeddings.shape[1]
        )

        if self.dimension != 384:

            raise ValueError(
                f"Expected 384-d embeddings, "
                f"got {self.dimension}-d."
            )

        # =================================================
        # BUILD FAISS HNSW
        # =================================================

        print(
            "[VectorRetriever] "
            "Building FAISS HNSW..."
        )

        # M = 32 gives a good balance between
        # recall, memory and search speed.
        index = faiss.IndexHNSWFlat(
            self.dimension,
            32,
            faiss.METRIC_INNER_PRODUCT
        )

        # Construction quality
        index.hnsw.efConstruction = 80

        # Search quality
        index.hnsw.efSearch = 32

        index.add(
            np.asarray(
                embeddings,
                dtype=np.float32
            )
        )

        self.index_faiss = index

        # =================================================
        # SAVE INDEX
        # =================================================

        try:

            faiss.write_index(
                self.index_faiss,
                faiss_path
            )

            print(
                "[VectorRetriever] "
                f"Saved FAISS HNSW index: "
                f"{faiss_path}"
            )

        except Exception as e:

            print(
                "[VectorRetriever] "
                f"Could not save FAISS index: {e}"
            )

        print(
            "[VectorRetriever] "
            f"HNSW ready: "
            f"{self.index_faiss.ntotal:,} vectors, "
            f"{self.dimension}-d"
        )

    # =====================================================
    # WARMUP
    # =====================================================

    def warmup(self):

        VectorRetriever.get_model()

        if (
            self.index_faiss
            is not None
        ):

            self.search(
                "warmup search query",
                top_k=3
            )

    # =====================================================
    # SEARCH
    # =====================================================

    def search(
        self,
        query: str,
        top_k: int = 3
    ) -> List[
        Dict[str, Any]
    ]:

        start = time.perf_counter()

        if (
            not self.chunks
            or self.index_faiss is None
        ):

            self.last_search_ms = (
                time.perf_counter()
                - start
            ) * 1000.0

            return []

        # Query embedding
        q_emb = (
            self.get_cached_embedding(
                query
            )
        )

        q_matrix = np.asarray(
            [q_emb],
            dtype=np.float32
        )

        # HNSW search
        scores, indices = (
            self.index_faiss.search(
                q_matrix,
                min(
                    top_k,
                    len(self.chunks)
                )
            )
        )

        results = []

        for idx, similarity in zip(
            indices[0],
            scores[0]
        ):

            if (
                idx >= 0
                and
                idx < len(self.chunks)
            ):

                item = dict(
                    self.chunks[idx]
                )

                item[
                    "similarity_score"
                ] = round(
                    float(
                        similarity
                    ),
                    4
                )

                results.append(
                    item
                )

        self.last_search_ms = (
            time.perf_counter()
            - start
        ) * 1000.0

        return results