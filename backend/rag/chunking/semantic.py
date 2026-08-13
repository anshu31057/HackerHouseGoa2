import re
from typing import List, Dict, Any
from backend.rag.chunking.base import Chunker

class SemanticChunker(Chunker):
    """Semantic chunking grouping related sentences based on term co-occurrence & topic similarity."""
    
    def __init__(self, similarity_threshold: float = 0.3):
        self.similarity_threshold = similarity_threshold

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'(?<=[.!?|।])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _jaccard_similarity(self, s1: str, s2: str) -> float:
        w1 = set(s1.lower().split())
        w2 = set(s2.lower().split())
        if not w1 or not w2:
            return 0.0
        return len(w1 & w2) / float(len(w1 | w2))

    def chunk(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        text = document.get("text", "")
        doc_id = document.get("doc_id") or document.get("passage_id") or document.get("id") or "doc_unknown"
        meta = document.get("metadata", {})
        source_doc = document.get("source_doc") or meta.get("source_doc") or doc_id
        title = document.get("title") or meta.get("title") or "Untitled Passage"
        sentences = self._split_sentences(text)
        chunks = []

        if not sentences:
            return chunks

        current_group = [sentences[0]]
        chunk_idx = 0

        for s in sentences[1:]:
            sim = self._jaccard_similarity(current_group[-1], s)
            if sim >= self.similarity_threshold or len(" ".join(current_group)) < 100:
                current_group.append(s)
            else:
                chunks.append({
                    "chunk_id": f"{doc_id}_sem_{chunk_idx}",
                    "doc_id": doc_id,
                    "text": " ".join(current_group),
                    "strategy": "semantic",
                    "metadata": {
                        "source_doc": source_doc,
                        "title": title,
                        "language": document.get("language", "en")
                    }
                })
                chunk_idx += 1
                current_group = [s]

        if current_group:
            chunks.append({
                "chunk_id": f"{doc_id}_sem_{chunk_idx}",
                "doc_id": doc_id,
                "text": " ".join(current_group),
                "strategy": "semantic",
                "metadata": {
                    "source_doc": source_doc,
                    "title": title,
                    "language": document.get("language", "en")
                }
            })

        return chunks
