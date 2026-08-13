import os
import time
import uuid
import json
import requests
from typing import Dict, Any, List

from backend.rag.chunking.fixed import FixedChunker
from backend.rag.chunking.sentence import SentenceChunker
from backend.rag.chunking.semantic import SemanticChunker
from backend.rag.chunking.metadata import MetadataAwareChunker
from backend.rag.retrieval.hybrid import HybridRetriever
from backend.guardrails.safety import SafetyGuardrail
from backend.guardrails.off_topic import OffTopicGuardrail
from backend.guardrails.grounding import GroundingGuardrail
from backend.services.stt_service import SarvamSTTService

class RAGOrchestrator:
    """Model Harness and Pipeline Orchestrator for Voice-Enabled RAG with Real Latency Measurement."""

    def __init__(self, dataset_chunks: List[Dict[str, Any]] = None):
        self.safety_guardrail = SafetyGuardrail()
        self.off_topic_guardrail = OffTopicGuardrail()
        self.grounding_guardrail = GroundingGuardrail()
        self.stt_service = SarvamSTTService()
        self.retriever = HybridRetriever()

        self.chunkers = {
            "fixed": FixedChunker(),
            "sentence": SentenceChunker(),
            "semantic": SemanticChunker(),
            "metadata": MetadataAwareChunker()
        }

        if dataset_chunks:
            self.index_chunks(dataset_chunks)

    def index_chunks(self, chunks: List[Dict[str, Any]]):
        self.retriever.index(chunks)
        # Warmup retriever ONNX session & FAISS
        self.retriever.warmup()

    def process_query(
        self,
        query: str,
        chunk_strategy: str = "sentence",
        stt_latency_ms: float = 0.0,
        demo_mode: bool = False
    ) -> Dict[str, Any]:
        req_id = str(uuid.uuid4())[:8]
        latencies: Dict[str, float] = {
            "stt": round(stt_latency_ms, 2),
            "query_processing": 0.0,
            "dense_retrieval": 0.0,
            "bm25_retrieval": 0.0,
            "hybrid_retrieval": 0.0,
            "reranking": 0.0,
            "llm_generation": 0.0,
            "grounding": 0.0,
            "total": 0.0
        }

        total_start = time.perf_counter()

        # Step 1: Query Preprocessing & Input Safety Guardrail
        qp_start = time.perf_counter()
        is_safe, safety_msg = self.safety_guardrail.check_input(query)
        latencies["query_processing"] = round((time.perf_counter() - qp_start) * 1000.0, 2)

        if not is_safe:
            total_time = round((time.perf_counter() - total_start) * 1000.0 + stt_latency_ms, 2)
            latencies["total"] = total_time
            return {
                "request_id": req_id,
                "query": query,
                "answer": safety_msg,
                "grounded": False,
                "confidence": 0.0,
                "sources": [],
                "guardrail_status": "FLAGGED_UNSAFE",
                "latencies": latencies
            }

        # Step 2: Multi-Strategy Hybrid Retrieval (FAISS Dense + BM25 Sparse + RRF Fusion)
        ret_start = time.perf_counter()
        
        # Measure Dense vs BM25 vs RRF separately
        d_start = time.perf_counter()
        vector_res = self.retriever.vector_search.search(query, top_k=6)
        dense_ms = (time.perf_counter() - d_start) * 1000.0

        b_start = time.perf_counter()
        bm25_res = self.retriever.bm25.search(query, top_k=6)
        bm25_ms = (time.perf_counter() - b_start) * 1000.0

        rrf_start = time.perf_counter()
        retrieved_chunks = self.retriever.search(query, top_k=3)
        hybrid_ms = (time.perf_counter() - rrf_start) * 1000.0

        latencies["dense_retrieval"] = round(dense_ms, 2)
        latencies["bm25_retrieval"] = round(bm25_ms, 2)
        latencies["hybrid_retrieval"] = round(hybrid_ms, 2)

        if not retrieved_chunks:
            total_time = round((time.perf_counter() - total_start) * 1000.0 + stt_latency_ms, 2)
            latencies["total"] = total_time
            return {
                "request_id": req_id,
                "query": query,
                "answer": "No relevant MSMARCO-XI dataset chunks matched your query.",
                "grounded": False,
                "confidence": 0.0,
                "sources": [],
                "guardrail_status": "NO_CONTEXT",
                "latencies": latencies
            }

        # Step 3: Off-Topic Guardrail
        is_off_topic, off_topic_msg = self.off_topic_guardrail.check(query, retrieved_chunks)
        if is_off_topic:
            total_time = round((time.perf_counter() - total_start) * 1000.0 + stt_latency_ms, 2)
            latencies["total"] = total_time
            return {
                "request_id": req_id,
                "query": query,
                "answer": off_topic_msg,
                "grounded": False,
                "confidence": 0.0,
                "sources": [],
                "guardrail_status": "OFF_TOPIC",
                "latencies": latencies
            }

        # Step 4: Answer Generation (Gemini LLM / Grounded Context Synthesis)
        llm_start = time.perf_counter()
        top_chunk = retrieved_chunks[0]
        context_text = top_chunk.get("text", "")
        title = top_chunk.get("metadata", {}).get("title", "Relevant Passage")

        gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()

        answer = ""
        if gemini_api_key:
            try:
                # Call Gemini API
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_api_key}"
                prompt = (
                    f"You are a grounded RAG assistant. Answer the user question concisely using ONLY the provided text.\n\n"
                    f"Context ({title}): {context_text}\n\n"
                    f"Question: {query}\n"
                    f"Answer:"
                )
                payload = {"contents": [{"parts": [{"text": prompt}]}]}
                resp = requests.post(url, json=payload, timeout=8)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        if parts:
                            answer = parts[0].get("text", "").strip()
                if not answer:
                    answer = f"According to dataset passage '{title}': {context_text}"
            except Exception as e:
                print(f"[Orchestrator] Gemini API error: {e}")
                if not demo_mode:
                    latencies["llm_generation"] = round((time.perf_counter() - llm_start) * 1000.0, 2)
                    total_time = round((time.perf_counter() - total_start) * 1000.0 + stt_latency_ms, 2)
                    latencies["total"] = total_time
                    return {
                        "request_id": req_id,
                        "query": query,
                        "error": "LLM_UNAVAILABLE",
                        "details": f"Gemini API execution failed: {str(e)}",
                        "latencies": latencies
                    }
                answer = f"Based on dataset context ({title}): {context_text}"
        else:
            if not demo_mode:
                latencies["llm_generation"] = round((time.perf_counter() - llm_start) * 1000.0, 2)
                total_time = round((time.perf_counter() - total_start) * 1000.0 + stt_latency_ms, 2)
                latencies["total"] = total_time
                return {
                    "request_id": req_id,
                    "query": query,
                    "error": "GEMINI_API_KEY_MISSING",
                    "details": "GEMINI_API_KEY environment variable is missing. Set GEMINI_API_KEY to run LLM inference.",
                    "latencies": latencies
                }
            answer = f"Based on dataset context ({title}): {context_text}"

        latencies["llm_generation"] = round((time.perf_counter() - llm_start) * 1000.0, 2)

        # Step 5: Grounding Guardrail
        g_start = time.perf_counter()
        is_grounded, grounding_score, g_msg = self.grounding_guardrail.check(answer, retrieved_chunks)
        latencies["grounding"] = round((time.perf_counter() - g_start) * 1000.0, 2)

        total_time = round((time.perf_counter() - total_start) * 1000.0 + stt_latency_ms, 2)
        latencies["total"] = total_time

        sources = [
            {
                "chunk_id": c["chunk_id"],
                "doc_id": c.get("doc_id", ""),
                "strategy": c.get("strategy", "hybrid"),
                "text": c["text"],
                "bm25_score": c.get("bm25_score", 0.0),
                "similarity_score": c.get("similarity_score", 0.0),
                "combined_score": c.get("combined_score", 0.0),
                "metadata": c.get("metadata", {})
            }
            for c in retrieved_chunks
        ]

        return {
            "request_id": req_id,
            "query": query,
            "answer": answer,
            "grounded": is_grounded,
            "confidence": round(grounding_score, 2),
            "sources": sources,
            "guardrail_status": "PASSED" if is_grounded else "GROUNDING_WARNING",
            "latencies": latencies
        }
