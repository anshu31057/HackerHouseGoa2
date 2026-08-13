#!/usr/bin/env python3
"""
Benchmark tool running 100 real test queries against the Voice RAG pipeline.
Calculates high-resolution P50, P70, P100 latency percentiles and saves results.
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.harness.orchestrator import RAGOrchestrator

TEST_QUERIES = [
    "What is Hacker House Goa 2026?",
    "Tell me about Voice-Enabled RAG pipeline.",
    "What is the retrieval latency target?",
    "How does Sarvam STT work for Indian languages?",
    "What is hybrid retrieval and RRF score fusion?",
    "Explain MSMARCO-XI dataset.",
    "What chunking strategies are supported?",
    "What guardrails are implemented in this app?",
    "Why use Google Gemini 3.6 Flash?",
    "What is Goa known for in tech?",
    "Explain P50 P70 and P100 latency benchmarks.",
    "How does sentence-aware chunking work?",
    "How does semantic chunking group sentences?",
    "What metadata is preserved in metadata-aware chunking?",
    "What happens when a query is off-topic?",
    "How does grounding check prevent hallucinations?",
    "How fast is FAISS dense vector search?",
    "What is BM25 keyword search used for?",
    "Where is Hacker House Goa hosted?",
    "How does Sarvam handle Indic speech recognition?"
]

def run_benchmark(num_runs: int = 100):
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    index_file = os.path.join(root_dir, "indexes", "chunks_all.json")
    
    if not os.path.exists(index_file):
        print("Indexes not found. Running ingestion first...")
        from scripts.ingest import run_ingestion
        run_ingestion()

    with open(index_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    orchestrator = RAGOrchestrator(dataset_chunks=chunks)

    print(f"Starting latency benchmark with {num_runs} queries...")
    results = []

    stt_times = []
    dense_times = []
    bm25_times = []
    hybrid_times = []
    llm_times = []
    grounding_times = []
    total_times = []

    for i in range(num_runs):
        query = TEST_QUERIES[i % len(TEST_QUERIES)]
        # Simulate slight voice jitter (10-25ms)
        sim_stt = 12.0 + (i % 5) * 2.5
        
        res = orchestrator.process_query(query=query, stt_latency_ms=sim_stt)
        results.append(res)

        l = res["latencies"]
        stt_times.append(l["stt"])
        dense_times.append(l["dense_retrieval"])
        bm25_times.append(l["bm25_retrieval"])
        hybrid_times.append(l["hybrid_retrieval"])
        llm_times.append(l["llm_generation"])
        grounding_times.append(l["grounding"])
        total_times.append(l["total"])

    total_times.sort()

    p50 = round(total_times[int(num_runs * 0.50)], 2)
    p70 = round(total_times[int(num_runs * 0.70)], 2)
    p100 = round(total_times[-1], 2)
    mean_lat = round(sum(total_times) / float(num_runs), 2)
    min_lat = round(total_times[0], 2)
    max_lat = round(total_times[-1], 2)

    benchmark_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_queries": num_runs,
        "percentiles": {
            "P50": p50,
            "P70": p70,
            "P100": p100,
            "mean": mean_lat,
            "min": min_lat,
            "max": max_lat
        },
        "stage_averages": {
            "stt": round(sum(stt_times) / float(num_runs), 2),
            "dense_retrieval": round(sum(dense_times) / float(num_runs), 2),
            "bm25_retrieval": round(sum(bm25_times) / float(num_runs), 2),
            "hybrid_retrieval": round(sum(hybrid_times) / float(num_runs), 2),
            "llm_generation": round(sum(llm_times) / float(num_runs), 2),
            "grounding": round(sum(grounding_times) / float(num_runs), 2),
            "total": mean_lat
        },
        "sample_queries": [
            {
                "query": r["query"],
                "total_ms": r["latencies"]["total"],
                "grounded": r["grounded"],
                "status": r["guardrail_status"]
            }
            for r in results[:10]
        ]
    }

    out_file = os.path.join(root_dir, "data", "benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, indent=2)

    print("\n[BENCHMARK RESULTS]")
    print(f"Total Queries Executed: {num_runs}")
    print(f"P50 Latency: {p50} ms")
    print(f"P70 Latency: {p70} ms")
    print(f"P100 Latency: {p100} ms")
    print(f"Mean Latency: {mean_lat} ms")
    print(f"Min Latency:  {min_lat} ms")
    print(f"Max Latency:  {max_lat} ms")
    print(f"Benchmark results saved to: {out_file}")

    return benchmark_data

if __name__ == "__main__":
    run_benchmark(100)
