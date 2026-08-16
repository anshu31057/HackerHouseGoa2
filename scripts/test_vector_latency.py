import json
import time

from backend.rag.retrieval.hybrid import HybridRetriever


with open(
    "data/chunks_all.json",
    "r",
    encoding="utf-8"
) as f:
    chunks = json.load(f)


print("=" * 70)
print("BUILDING HYBRID RETRIEVER")
print("=" * 70)

start = time.perf_counter()

retriever = HybridRetriever()
retriever.index(chunks)
retriever.warmup()

build_ms = (
    time.perf_counter() - start
) * 1000

print(
    f"Ready in: {build_ms:.2f} ms"
)


queries = [
    "what was the immediate impact of the success of the manhattan project?",
    "what is the largest city in the United States?",
    "what is cutting edge technology?",
    "what is the capital of India?",
    "how does technology impact our future?"
]


print("\n" + "=" * 70)
print("HYBRID RRF LATENCY TEST")
print("=" * 70)


times = []

for query in queries:

    start = time.perf_counter()

    results = retriever.search(
        query,
        top_k=3
    )

    wall_ms = (
        time.perf_counter() - start
    ) * 1000

    times.append(wall_ms)

    timings = retriever.get_timings()

    print("\n" + "-" * 70)

    print(
        f"Total wall time : {wall_ms:.2f} ms"
    )

    print(
        f"FAISS           : "
        f"{timings['dense_retrieval']:.2f} ms"
    )

    print(
        f"BM25            : "
        f"{timings['bm25_retrieval']:.2f} ms"
    )

    print(
        f"Parallel        : "
        f"{timings['parallel_retrieval']:.2f} ms"
    )

    print(
        f"RRF             : "
        f"{timings['hybrid_retrieval']:.2f} ms"
    )

    print(
        "Query:",
        query
    )

    if results:

        print(
            "Top score:",
            results[0].get(
                "combined_score",
                0
            )
        )

        print(
            "Result:",
            results[0]["text"][:180]
        )


print("\n" + "=" * 70)
print("HYBRID SUMMARY")
print("=" * 70)

print(
    f"Average: "
    f"{sum(times) / len(times):.2f} ms"
)

print(
    f"Min: "
    f"{min(times):.2f} ms"
)

print(
    f"Max: "
    f"{max(times):.2f} ms"
)

print("=" * 70)