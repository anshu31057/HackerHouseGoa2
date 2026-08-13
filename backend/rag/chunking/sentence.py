import re
from typing import List, Dict, Any
from backend.rag.chunking.base import Chunker

class SentenceChunker(Chunker):
    """Sentence-aware chunking splitting on punctuation boundaries."""
    
    def __init__(self, max_sentences_per_chunk: int = 2):
        self.max_sentences_per_chunk = max_sentences_per_chunk

    def _split_sentences(self, text: str) -> List[str]:
        # Split on sentence boundaries including Indic sentence delimiters (| or ।)
        sentences = re.split(r'(?<=[.!?|।])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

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

        chunk_idx = 0
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            group = sentences[i:i + self.max_sentences_per_chunk]
            chunk_text = " ".join(group)
            
            chunks.append({
                "chunk_id": f"{doc_id}_sent_{chunk_idx}",
                "doc_id": doc_id,
                "text": chunk_text,
                "strategy": "sentence",
                "metadata": {
                    "source_doc": source_doc,
                    "title": title,
                    "language": document.get("language", "en"),
                    "sentence_count": len(group)
                }
            })
            chunk_idx += 1

        return chunks
