from typing import List, Dict, Any
from backend.rag.chunking.base import Chunker

class MetadataAwareChunker(Chunker):
    """Metadata-aware chunking preserving title, source IDs, language, and structured attributes."""
    
    def __init__(self, target_len: int = 200):
        self.target_len = target_len

    def chunk(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        text = document.get("text", "")
        doc_id = document.get("doc_id") or document.get("passage_id") or document.get("id") or "doc_unknown"
        meta = document.get("metadata", {})
        source_doc = document.get("source_doc") or meta.get("source_doc") or doc_id
        title = document.get("title") or meta.get("title") or "Untitled Passage"
        lang = document.get("language", "en")

        formatted_prefix = f"[{title} | Doc: {source_doc} | Lang: {lang}] "
        full_text = formatted_prefix + text

        return [{
            "chunk_id": f"{doc_id}_meta_0",
            "doc_id": doc_id,
            "text": full_text,
            "strategy": "metadata",
            "metadata": {
                "source_doc": source_doc,
                "title": title,
                "language": lang,
                "has_metadata_prefix": True
            }
        }]
