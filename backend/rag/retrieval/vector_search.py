import os
import math
import numpy as np
import faiss
from typing import List, Dict, Any, Optional
from fastembed import TextEmbedding

class VectorRetriever:
    """FAISS-based Dense Vector Retriever with ONNX FastEmbed models and query caching."""
    _model: Optional[TextEmbedding] = None
    _query_cache: Dict[str, np.ndarray] = {}
    _cache_max_size: int = 512

    def __init__(self, dimension: int = 384):
        self.chunks: List[Dict[str, Any]] = []
        self.index_faiss: Optional[faiss.IndexFlatIP] = None
        self.dimension = dimension

    @classmethod
    def get_model(cls) -> TextEmbedding:
        if cls._model is None:
            # Persistent embedding model loaded ONCE during application startup
            cls._model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
            # Model Warm-up
            list(cls._model.embed(["warmup query for fastembed onnx"]))
        return cls._model

    @classmethod
    def get_cached_embedding(cls, query: str) -> np.ndarray:
        q_clean = query.strip().lower()
        if q_clean in cls._query_cache:
            return cls._query_cache[q_clean]

        model = cls.get_model()
        emb_list = list(model.embed([query]))
        emb = np.array(emb_list[0], dtype=np.float32)
        
        # L2 Normalize
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm

        # Bound cache size
        if len(cls._query_cache) >= cls._cache_max_size:
            cls._query_cache.pop(next(iter(cls._query_cache)))
            
        cls._query_cache[q_clean] = emb
        return emb

    def index(self, chunks: List[Dict[str, Any]], embeddings: Optional[np.ndarray] = None):
        self.chunks = chunks
        if not chunks:
            return

        rootDir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        faiss_path = os.path.join(rootDir, "indexes", "faiss.index")
        emb_path = os.path.join(rootDir, "indexes", "embeddings.npy")

        if embeddings is None and os.path.exists(faiss_path):
            try:
                self.index_faiss = faiss.read_index(faiss_path)
                self.dimension = self.index_faiss.d
                print(f"[VectorRetriever] Loaded persistent FAISS index from {faiss_path} ({self.index_faiss.ntotal} vectors)")
                return
            except Exception as e:
                print(f"[VectorRetriever] Failed to read FAISS index from file: {e}")

        if embeddings is None and os.path.exists(emb_path):
            try:
                embeddings = np.load(emb_path)
                print(f"[VectorRetriever] Loaded precomputed embeddings from {emb_path} shape {embeddings.shape}")
            except Exception as e:
                print(f"[VectorRetriever] Failed to load embeddings.npy: {e}")

        if embeddings is None:
            print(f"[VectorRetriever] Computing FastEmbed dense embeddings for {len(chunks)} chunks...")
            model = self.get_model()
            texts = [c["text"] for c in chunks]
            raw_embs = list(model.embed(texts, batch_size=64))
            embeddings = np.array(raw_embs, dtype=np.float32)

            # L2 Normalization for Inner Product search (equivalent to Cosine Similarity)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embeddings = embeddings / norms

            os.makedirs(os.path.dirname(emb_path), exist_ok=True)
            try:
                np.save(emb_path, embeddings)
            except Exception as e:
                print(f"[VectorRetriever] Could not save embeddings.npy: {e}")

        self.dimension = embeddings.shape[1]
        self.index_faiss = faiss.IndexFlatIP(self.dimension)
        self.index_faiss.add(embeddings)

        try:
            faiss.write_index(self.index_faiss, faiss_path)
            print(f"[VectorRetriever] Saved persistent FAISS index to {faiss_path}")
        except Exception as e:
            print(f"[VectorRetriever] Could not write faiss.index: {e}")

    def warmup(self):
        """Warm up model and FAISS search threadpool."""
        VectorRetriever.get_model()
        if self.index_faiss is not None:
            self.search("warmup search query", top_k=3)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.chunks or self.index_faiss is None:
            return []

        q_emb = self.get_cached_embedding(query)
        q_matrix = np.array([q_emb], dtype=np.float32)

        scores, indices = self.index_faiss.search(q_matrix, min(top_k, len(self.chunks)))

        results = []
        for idx, sim in zip(indices[0], scores[0]):
            if idx >= 0 and idx < len(self.chunks):
                item = dict(self.chunks[idx])
                item["similarity_score"] = round(float(sim), 4)
                results.append(item)

        return results
