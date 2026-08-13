import math
import re
from typing import List, Dict, Any

class BM25Retriever:
    """Inverted-Index BM25 Keyword Retrieval implementation for sub-millisecond scoring."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_len = []
        self.avg_doc_len = 0.0
        self.doc_count = 0
        self.df = {}
        self.idf = {}
        self.chunks = []
        # Inverted index: token -> list of (doc_idx, tf)
        self.inverted_index = {}

    def _tokenize(self, text: str) -> List[str]:
        return [w.lower() for w in re.findall(r'\w+', text)]

    def index(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        self.doc_count = len(chunks)
        if self.doc_count == 0:
            return

        self.doc_len = []
        self.df = {}
        self.inverted_index = {}

        total_words = 0
        for idx, chunk in enumerate(chunks):
            tokens = self._tokenize(chunk["text"])
            self.doc_len.append(len(tokens))
            total_words += len(tokens)

            tf_map = {}
            for token in tokens:
                tf_map[token] = tf_map.get(token, 0) + 1

            for token, tf in tf_map.items():
                self.df[token] = self.df.get(token, 0) + 1
                if token not in self.inverted_index:
                    self.inverted_index[token] = []
                self.inverted_index[token].append((idx, tf))

        self.avg_doc_len = total_words / float(self.doc_count) if self.doc_count > 0 else 1.0

        # Calculate IDF
        self.idf = {}
        for token, freq in self.df.items():
            self.idf[token] = math.log((self.doc_count - freq + 0.5) / (freq + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.chunks or self.doc_count == 0:
            return []

        query_tokens = set(self._tokenize(query))
        if not query_tokens:
            return []

        doc_scores = {}

        for qt in query_tokens:
            if qt not in self.inverted_index:
                continue

            idf_val = self.idf.get(qt, 0.1)
            posting_list = self.inverted_index[qt]

            for doc_idx, tf in posting_list:
                doc_l = self.doc_len[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_l / self.avg_doc_len))
                term_score = idf_val * (tf * (self.k1 + 1.0)) / denom
                doc_scores[doc_idx] = doc_scores.get(doc_idx, 0.0) + term_score

        if not doc_scores:
            return []

        # Sort top-k doc indices by score
        ranked = sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

        results = []
        for idx, score in ranked:
            item = dict(self.chunks[idx])
            item["bm25_score"] = round(score, 4)
            results.append(item)

        return results
