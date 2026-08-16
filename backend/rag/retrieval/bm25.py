import math
import re
import time
from typing import List, Dict, Any


class BM25Retriever:
    """
    In-memory BM25 keyword retriever.

    Keeps the existing inverted-index implementation,
    with real search latency instrumentation.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75
    ):
        self.k1 = k1
        self.b = b

        self.doc_len = []
        self.avg_doc_len = 0.0
        self.doc_count = 0

        self.df = {}
        self.idf = {}

        self.chunks = []

        # token -> [(doc_idx, term_frequency)]
        self.inverted_index = {}

        # Real wall-clock time of latest BM25 search.
        self.last_search_ms = 0.0

    # =====================================================
    # TOKENIZER
    # =====================================================

    def _tokenize(
        self,
        text: str
    ) -> List[str]:

        return [
            word.lower()
            for word in re.findall(
                r"\w+",
                text
            )
        ]

    # =====================================================
    # BUILD INDEX
    # =====================================================

    def index(
        self,
        chunks: List[
            Dict[str, Any]
        ]
    ):

        self.chunks = chunks
        self.doc_count = len(chunks)

        if self.doc_count == 0:
            return

        self.doc_len = []
        self.df = {}
        self.inverted_index = {}

        total_words = 0

        for idx, chunk in enumerate(
            chunks
        ):

            tokens = self._tokenize(
                chunk["text"]
            )

            self.doc_len.append(
                len(tokens)
            )

            total_words += len(tokens)

            tf_map = {}

            for token in tokens:

                tf_map[token] = (
                    tf_map.get(
                        token,
                        0
                    ) + 1
                )

            for token, tf in tf_map.items():

                self.df[token] = (
                    self.df.get(
                        token,
                        0
                    ) + 1
                )

                if token not in self.inverted_index:
                    self.inverted_index[token] = []

                self.inverted_index[token].append(
                    (idx, tf)
                )

        self.avg_doc_len = (
            total_words
            / float(self.doc_count)
            if self.doc_count > 0
            else 1.0
        )

        # =================================================
        # IDF
        # =================================================

        self.idf = {}

        for token, freq in self.df.items():

            self.idf[token] = math.log(
                (
                    self.doc_count
                    - freq
                    + 0.5
                )
                /
                (
                    freq
                    + 0.5
                )
                + 1.0
            )

        print(
            "[BM25Retriever] "
            f"Indexed {self.doc_count:,} documents "
            f"with {len(self.inverted_index):,} unique terms."
        )

    # =====================================================
    # SEARCH
    # =====================================================

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> List[
        Dict[str, Any]
    ]:

        start = time.perf_counter()

        if (
            not self.chunks
            or self.doc_count == 0
        ):

            self.last_search_ms = (
                time.perf_counter()
                - start
            ) * 1000.0

            return []

        query_tokens = set(
            self._tokenize(query)
        )

        if not query_tokens:

            self.last_search_ms = (
                time.perf_counter()
                - start
            ) * 1000.0

            return []

        doc_scores = {}

        # =================================================
        # BM25 SCORING
        # =================================================

        for query_token in query_tokens:

            if (
                query_token
                not in self.inverted_index
            ):
                continue

            idf_value = self.idf.get(
                query_token,
                0.1
            )

            posting_list = (
                self.inverted_index[
                    query_token
                ]
            )

            for (
                doc_idx,
                tf
            ) in posting_list:

                doc_length = (
                    self.doc_len[
                        doc_idx
                    ]
                )

                denominator = (
                    tf
                    + self.k1
                    * (
                        1.0
                        - self.b
                        + self.b
                        * (
                            doc_length
                            / self.avg_doc_len
                        )
                    )
                )

                term_score = (
                    idf_value
                    * (
                        tf
                        * (
                            self.k1
                            + 1.0
                        )
                    )
                    / denominator
                )

                doc_scores[
                    doc_idx
                ] = (
                    doc_scores.get(
                        doc_idx,
                        0.0
                    )
                    + term_score
                )

        if not doc_scores:

            self.last_search_ms = (
                time.perf_counter()
                - start
            ) * 1000.0

            return []

        # =================================================
        # TOP-K
        # =================================================

        ranked = sorted(
            doc_scores.items(),
            key=lambda item:
                item[1],
            reverse=True
        )[:top_k]

        results = []

        for (
            idx,
            score
        ) in ranked:

            item = dict(
                self.chunks[idx]
            )

            item[
                "bm25_score"
            ] = round(
                float(score),
                4
            )

            results.append(
                item
            )

        # =================================================
        # REAL LATENCY
        # =================================================

        self.last_search_ms = (
            time.perf_counter()
            - start
        ) * 1000.0

        return results