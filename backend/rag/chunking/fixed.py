from typing import List, Dict, Any
from backend.rag.chunking.base import Chunker

class FixedChunker(Chunker):
    """Fixed-size character/word chunking with configurable size and overlap."""
    
    def __init__(self, chunk_size: int = 150, chunk_overlap: int = 30):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        text = document.get("text", "")
        doc_id = document.get("doc_id") or document.get("passage_id") or document.get("id") or "doc_unknown"
        meta = document.get("metadata", {})
        source_doc = document.get("source_doc") or meta.get("source_doc") or doc_id
        title = document.get("title") or meta.get("title") or "Untitled Passage"
        chunks = []
        
        words = text.split()
        if not words:
            return chunks

        step = max(1, self.chunk_size - self.chunk_overlap)
        chunk_idx = 0

        for i in range(0, len(words), step):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            
            chunks.append({
                "chunk_id": f"{doc_id}_fixed_{chunk_idx}",
                "doc_id": doc_id,
                "text": chunk_text,
                "strategy": "fixed",
                "metadata": {
                    "source_doc": source_doc,
                    "title": title,
                    "language": document.get("language", "en"),
                    "start_word": i,
                    "end_word": i + len(chunk_words)
                }
            })
            chunk_idx += 1
            if i + self.chunk_size >= len(words):
                break

        return chunks
