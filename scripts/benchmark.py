#!/usr/bin/env python3

"""
Real latency benchmark for Hacker House Goa Voice RAG.

Measures:
- FAISS HNSW retrieval
- BM25 retrieval
- Parallel hybrid retrieval
- RRF fusion
- End-to-end retrieval wall time

No fake STT latency.
No fake benchmark numbers.
"""

import os
import sys
import json
import time
import statistics


# ---------------------------------------------------------
# Project root
# ---------------------------------------------------------

ROOT_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.insert(
    0,
    ROOT_DIR
)


from backend.rag.retrieval.hybrid import HybridRetriever


# ---------------------------------------------------------
# Real test queries
# ---------------------------------------------------------

TEST_QUERIES = [
    "What was the immediate impact of the success of the Manhattan Project?",
    "What is the largest city in the United States?",
    "What is cutting edge technology?",
    "What is the capital of India?",
    "How does technology impact our future?",
    "What is artificial intelligence?",
    "What is machine learning?",
    "What is computer science?",
    "What is the internet?",
    "What is cloud computing?",
    "What is a database?",
    "What is natural language processing?",
    "What is deep learning?",
    "What is a neural network?",
    "What is data science?",
    "What is information retrieval?",
    "What is search engine optimization?",
    "What is cybersecurity?",
    "What is blockchain?",
    "What is an operating system?"
]


# ---------------------------------------------------------
# Percentile
# ---------------------------------------------------------

def percentile(
    values,
    p
):
    """
    Calculate percentile using linear interpolation.
    """

    if not values:
        return 0.0

    values = sorted(values)

    if len(values) == 1:
        return float(values[0])

    position = (
        (len(values) - 1)
        * (p / 100.0)
    )

    lower = int(position)

    upper = min(
        lower + 1,
        len(values) - 1
    )

    fraction = (
        position - lower
    )

    return (
        values[lower]
        +
        (
            values[upper]
            - values[lower]
        )
        * fraction
    )


# ---------------------------------------------------------
# Benchmark
# ---------------------------------------------------------

def run_benchmark(
    num_runs=100
):

    print("=" * 70)
    print("HACKER HOUSE GOA — REAL RETRIEVAL BENCHMARK")
    print("=" * 70)

    # -----------------------------------------------------
    # Dataset
    # -----------------------------------------------------

    dataset_file = os.path.join(
        ROOT_DIR,
        "data",
        "chunks_all.json"
    )

    if not os.path.exists(
        dataset_file
    ):

        raise FileNotFoundError(
            f"Dataset not found: "
            f"{dataset_file}"
        )

    print(
        f"\nDataset: {dataset_file}"
    )

    with open(
        dataset_file,
        "r",
        encoding="utf-8"
    ) as f:

        chunks = json.load(f)

    print(
        f"Chunks: {len(chunks):,}"
    )

    # -----------------------------------------------------
    # Language stats
    # -----------------------------------------------------

    languages = {}

    for chunk in chunks:

        language = (
            chunk
            .get("metadata", {})
            .get("language", "unknown")
        )

        languages[language] = (
            languages.get(
                language,
                0
            )
            + 1
        )

    print(
        f"Languages: {languages}"
    )

    # -----------------------------------------------------
    # Build retriever
    # -----------------------------------------------------

    print(
        "\nBuilding hybrid retriever..."
    )

    build_start = time.perf_counter()

    retriever = HybridRetriever()

    retriever.index(
        chunks
    )

    retriever.warmup()

    build_time = (
        time.perf_counter()
        - build_start
    ) * 1000.0

    print(
        f"Retriever ready in "
        f"{build_time:.2f} ms"
    )

    # -----------------------------------------------------
    # Benchmark arrays
    # -----------------------------------------------------

    total_times = []
    dense_times = []
    bm25_times = []
    parallel_times = []
    rrf_times = []

    query_results = []

    # -----------------------------------------------------
    # Run
    # -----------------------------------------------------

    print(
        f"\nRunning {num_runs} real queries..."
    )

    for i in range(
        num_runs
    ):

        query = TEST_QUERIES[
            i % len(TEST_QUERIES)
        ]

        start = time.perf_counter()

        results = retriever.search(
            query,
            top_k=3
        )

        wall_time = (
            time.perf_counter()
            - start
        ) * 1000.0

        timings = (
            retriever.get_timings()
        )

        total_times.append(
            wall_time
        )

        dense_times.append(
            timings.get(
                "dense_retrieval",
                0.0
            )
        )

        bm25_times.append(
            timings.get(
                "bm25_retrieval",
                0.0
            )
        )

        parallel_times.append(
            timings.get(
                "parallel_retrieval",
                0.0
            )
        )

        rrf_times.append(
            timings.get(
                "hybrid_retrieval",
                0.0
            )
        )

        query_results.append(
            {
                "query":
                    query,

                "total_ms":
                    round(
                        wall_time,
                        2
                    ),

                "results":
                    len(results),

                "top_score":
                    (
                        round(
                            results[0].get(
                                "combined_score",
                                0.0
                            ),
                            4
                        )
                        if results
                        else 0.0
                    )
            }
        )

        if (
            (i + 1) % 10
            == 0
        ):

            print(
                f"Completed "
                f"{i + 1}/{num_runs}"
            )

    # -----------------------------------------------------
    # Statistics
    # -----------------------------------------------------

    avg_total = (
        statistics.mean(
            total_times
        )
    )

    avg_dense = (
        statistics.mean(
            dense_times
        )
    )

    avg_bm25 = (
        statistics.mean(
            bm25_times
        )
    )

    avg_parallel = (
        statistics.mean(
            parallel_times
        )
    )

    avg_rrf = (
        statistics.mean(
            rrf_times
        )
    )

    # -----------------------------------------------------
    # Results
    # -----------------------------------------------------

    benchmark_data = {

        "timestamp":
            time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime()
            ),

        "benchmark_type":
            "real_retrieval",

        "total_queries":
            num_runs,

        "dataset": {
            "name":
                "ai4bharat/MSMARCO-XI",

            "chunks":
                len(chunks),

            "languages":
                languages
        },

        "index": {
            "vector":
                "FAISS HNSW",

            "dimension":
                384,

            "bm25":
                True,

            "fusion":
                "RRF"
        },

        "percentiles": {

            "P50":
                round(
                    percentile(
                        total_times,
                        50
                    ),
                    2
                ),

            "P70":
                round(
                    percentile(
                        total_times,
                        70
                    ),
                    2
                ),

            "P90":
                round(
                    percentile(
                        total_times,
                        90
                    ),
                    2
                ),

            "P95":
                round(
                    percentile(
                        total_times,
                        95
                    ),
                    2
                ),

            "P99":
                round(
                    percentile(
                        total_times,
                        99
                    ),
                    2
                ),

            "P100":
                round(
                    max(
                        total_times
                    ),
                    2
                )
        },

        "summary": {

            "mean":
                round(
                    avg_total,
                    2
                ),

            "min":
                round(
                    min(
                        total_times
                    ),
                    2
                ),

            "max":
                round(
                    max(
                        total_times
                    ),
                    2
                )
        },

        "stage_averages": {

            "dense_retrieval":
                round(
                    avg_dense,
                    2
                ),

            "bm25_retrieval":
                round(
                    avg_bm25,
                    2
                ),

            "parallel_retrieval":
                round(
                    avg_parallel,
                    2
                ),

            "rrf_fusion":
                round(
                    avg_rrf,
                    2
                ),

            "total_retrieval":
                round(
                    avg_total,
                    2
                )
        },

        "sample_queries":
            query_results[:10]
    }

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    output_file = os.path.join(
        ROOT_DIR,
        "data",
        "benchmark_results.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            benchmark_data,
            f,
            indent=2,
            ensure_ascii=False
        )

    # -----------------------------------------------------
    # Print
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)

    print(
        f"Queries : {num_runs}"
    )

    print(
        f"P50     : "
        f"{benchmark_data['percentiles']['P50']} ms"
    )

    print(
        f"P70     : "
        f"{benchmark_data['percentiles']['P70']} ms"
    )

    print(
        f"P90     : "
        f"{benchmark_data['percentiles']['P90']} ms"
    )

    print(
        f"P95     : "
        f"{benchmark_data['percentiles']['P95']} ms"
    )

    print(
        f"P99     : "
        f"{benchmark_data['percentiles']['P99']} ms"
    )

    print(
        f"P100    : "
        f"{benchmark_data['percentiles']['P100']} ms"
    )

    print(
        f"Mean    : "
        f"{benchmark_data['summary']['mean']} ms"
    )

    print(
        f"Min     : "
        f"{benchmark_data['summary']['min']} ms"
    )

    print(
        f"Max     : "
        f"{benchmark_data['summary']['max']} ms"
    )

    print("\nStage averages:")

    print(
        f"FAISS   : {avg_dense:.2f} ms"
    )

    print(
        f"BM25    : {avg_bm25:.2f} ms"
    )

    print(
        f"Parallel: {avg_parallel:.2f} ms"
    )

    print(
        f"RRF     : {avg_rrf:.2f} ms"
    )

    print(
        f"Total   : {avg_total:.2f} ms"
    )

    print(
        f"\nSaved: {output_file}"
    )

    print("=" * 70)

    return benchmark_data


if __name__ == "__main__":

    run_benchmark(100)