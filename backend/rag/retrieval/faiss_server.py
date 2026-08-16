#!/usr/bin/env python3

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from backend.rag.retrieval.vector_search import VectorRetriever


ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)

DATA_FILE = os.path.join(
    ROOT,
    "data",
    "chunks_all.json"
)

HOST = "127.0.0.1"
PORT = int(os.environ.get("FAISS_PORT", "8765"))

TOP_K_DEFAULT = 8


print("=" * 60)
print("FAISS RETRIEVAL SERVICE")
print("=" * 60)

print(f"Dataset: {DATA_FILE}")


if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )


with open(DATA_FILE, "r", encoding="utf-8") as f:
    CHUNKS = json.load(f)


print(f"Chunks: {len(CHUNKS):,}")

RETRIEVER = VectorRetriever(
    dimension=384
)

print("Loading FAISS index...")

RETRIEVER.index(CHUNKS)

RETRIEVER.warmup()

print(
    f"FAISS READY: {RETRIEVER.index_faiss.ntotal:,} vectors"
)

print(f"Listening on http://{HOST}:{PORT}")


class Handler(BaseHTTPRequestHandler):

    def _send_json(self, status, payload):

        body = json.dumps(
            payload,
            ensure_ascii=False
        ).encode("utf-8")

        self.send_response(status)

        self.send_header(
            "Content-Type",
            "application/json; charset=utf-8"
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.send_header(
            "Access-Control-Allow-Origin",
            "*"
        )

        self.end_headers()

        self.wfile.write(body)

    def do_GET(self):

        if self.path == "/health":

            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "FAISS HNSW",
                    "chunks": len(CHUNKS),
                    "vectors": (
                        RETRIEVER.index_faiss.ntotal
                        if RETRIEVER.index_faiss
                        else 0
                    ),
                    "dimension": RETRIEVER.dimension,
                    "model": "BAAI/bge-small-en-v1.5"
                }
            )

            return

        self._send_json(
            404,
            {
                "error": "Not found"
            }
        )

    def do_POST(self):

        if self.path != "/search":

            self._send_json(
                404,
                {
                    "error": "Not found"
                }
            )

            return

        try:

            length = int(
                self.headers.get(
                    "Content-Length",
                    "0"
                )
            )

            raw = self.rfile.read(length)

            payload = json.loads(
                raw.decode("utf-8")
            )

            query = str(
                payload.get("query", "")
            ).strip()

            top_k = int(
                payload.get(
                    "top_k",
                    TOP_K_DEFAULT
                )
            )

            if not query:

                self._send_json(
                    400,
                    {
                        "error": "query is required"
                    }
                )

                return

            top_k = max(
                1,
                min(top_k, 20)
            )

            results = RETRIEVER.search(
                query,
                top_k=top_k
            )

            output = []

            for item in results:

                output.append(
                    {
                        "chunk_id":
                            item.get(
                                "chunk_id",
                                ""
                            ),

                        "doc_id":
                            item.get(
                                "doc_id",
                                ""
                            ),

                        "text":
                            item.get(
                                "text",
                                ""
                            ),

                        "strategy":
                            item.get(
                                "strategy",
                                ""
                            ),

                        "metadata":
                            item.get(
                                "metadata",
                                {}
                            ),

                        "similarity_score":
                            item.get(
                                "similarity_score",
                                0
                            )
                    }
                )

            self._send_json(
                200,
                {
                    "query": query,
                    "results": output,
                    "latency_ms":
                        RETRIEVER.last_search_ms
                }
            )

        except Exception as e:

            self._send_json(
                500,
                {
                    "error": str(e)
                }
            )

    def log_message(
        self,
        format,
        *args
    ):
        return


server = ThreadingHTTPServer(
    (HOST, PORT),
    Handler
)

server.serve_forever()