#!/usr/bin/env python3
"""
Offline Ingestion Pipeline for MSMARCO-XI dataset.
Applies multiple chunking strategies and generates persisted indexes.
"""
import os
import sys
import json

# Ensure parent directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.rag.chunking.fixed import FixedChunker
from backend.rag.chunking.sentence import SentenceChunker
from backend.rag.chunking.semantic import SemanticChunker
from backend.rag.chunking.metadata import MetadataAwareChunker

def run_ingestion():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(root_dir, "data")
    indexes_dir = os.path.join(root_dir, "indexes")
    
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(indexes_dir, exist_ok=True)

    input_file = os.path.join(data_dir, "msmarco_xi_dataset.json")
    if not os.path.exists(input_file):
        input_file = os.path.join(data_dir, "msmarco_xi_sample.json")
    with open(input_file, "r", encoding="utf-8") as f:
        documents = json.load(f)

    print(f"Loaded {len(documents)} source documents from MSMARCO-XI dataset.")

    chunkers = {
        "fixed": FixedChunker(chunk_size=40, chunk_overlap=10),
        "sentence": SentenceChunker(max_sentences_per_chunk=2),
        "semantic": SemanticChunker(similarity_threshold=0.25),
        "metadata": MetadataAwareChunker()
    }

    all_chunks = []
    chunk_counts = {}

    for strat_name, chunker in chunkers.items():
        strat_chunks = []
        for doc in documents:
            chunks = chunker.chunk(doc)
            strat_chunks.extend(chunks)
        
        chunk_counts[strat_name] = len(strat_chunks)
        all_chunks.extend(strat_chunks)

        # Save strategy-specific chunk store
        strat_out = os.path.join(indexes_dir, f"chunks_{strat_name}.json")
        with open(strat_out, "w", encoding="utf-8") as f:
            json.dump(strat_chunks, f, indent=2)

    # Save combined chunk index
    combined_out = os.path.join(indexes_dir, "chunks_all.json")
    with open(combined_out, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print("\n[Ingestion Complete]")
    for strat, count in chunk_counts.items():
        print(f" - Strategy '{strat}': {count} chunks generated")
    print(f"Total chunks indexed and persisted: {len(all_chunks)}")
    print(f"Saved index artifact: {combined_out}")

if __name__ == "__main__":
    run_ingestion()
