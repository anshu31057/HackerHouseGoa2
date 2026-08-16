import json
import os
import sys
from typing import Any

try:
    from datasets import load_dataset
except ImportError:
    print("\n[ERROR] datasets package missing.")
    print("Run:")
    print("  pip install datasets")
    sys.exit(1)


DATASET_NAME = "ai4bharat/MSMARCO-XI"
LANGUAGE = os.getenv("MSMARCO_LANGUAGE", "hi")
SPLIT = os.getenv("MSMARCO_SPLIT", "train")

# We don't need 55 GB.
# Stop after enough real passages are collected.
TARGET_PASSAGES = int(os.getenv("TARGET_PASSAGES", "4000"))

ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

DATA_DIR = os.path.join(ROOT_DIR, "data")
OUT_FILE = os.path.join(
    DATA_DIR,
    "msmarco_xi_dataset.jsonl"
)

QUERIES_FILE = os.path.join(
    DATA_DIR,
    "msmarco_xi_queries.jsonl"
)


def first_non_empty(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        for item in value:
            text = first_non_empty(item)
            if text:
                return text

    if isinstance(value, dict):
        for key in (
            "text",
            "passage",
            "content",
            "translated",
            "Translated_passages",
            "English_passages",
        ):
            if key in value:
                text = first_non_empty(value[key])
                if text:
                    return text

    return ""


def extract_passages(row: dict) -> list[str]:
    passages = row.get("passages")

    if isinstance(passages, dict):
        translated = passages.get("Translated_passages")
        english = passages.get("English_passages")

        # Prefer translated Indic text.
        values = translated or english or []

        if isinstance(values, list):
            return [
                str(x).strip()
                for x in values
                if str(x).strip()
            ]

        text = first_non_empty(values)
        return [text] if text else []

    if isinstance(passages, list):
        result = []

        for item in passages:
            text = first_non_empty(item)

            if text:
                result.append(text)

        return result

    text = first_non_empty(passages)

    return [text] if text else []


def extract_query(row: dict) -> str:
    for key in (
        "query",
        "Eng_Query",
        "question",
    ):
        value = row.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def extract_answer(row: dict) -> str:
    for key in (
        "Answer",
        "answer",
        "Eng_Answer",
    ):
        value = row.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def download_streaming():
    os.makedirs(DATA_DIR, exist_ok=True)

    # Remove old synthetic dataset.
    for path in (OUT_FILE, QUERIES_FILE):
        if os.path.exists(path):
            os.remove(path)

    print("=" * 70)
    print("MSMARCO-XI REAL STREAMING DATASET")
    print("=" * 70)

    print(f"Dataset : {DATASET_NAME}")
    print(f"Language: {LANGUAGE}")
    print(f"Split   : {SPLIT}")
    print(f"Target  : {TARGET_PASSAGES} passages")
    print()
    print("IMPORTANT: streaming=True")
    print("The complete 55+ GB dataset will NOT be downloaded.")
    print("=" * 70)

    HINDI_PARQUET_URL = (
        "https://huggingface.co/datasets/"
        "ai4bharat/MSMARCO-XI/resolve/main/"
        "train/hintrain.parquet"
    )
    dataset = load_dataset(
    "parquet",
    data_files={
        "train": HINDI_PARQUET_URL
    },
    split="train",
    streaming=True,
)

    passage_count = 0
    row_count = 0
    query_count = 0

    seen_passages = set()

    with open(
        OUT_FILE,
        "w",
        encoding="utf-8"
    ) as passage_file, open(
        QUERIES_FILE,
        "w",
        encoding="utf-8"
    ) as query_file:

        for row in dataset:
            row_count += 1

            query = extract_query(row)
            answer = extract_answer(row)

            query_id = row.get(
                "query_id",
                row_count
            )

            if query:
                query_file.write(
                    json.dumps(
                        {
                            "query_id": query_id,
                            "query": query,
                            "answer": answer,
                            "language": LANGUAGE,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                query_count += 1

            passages = extract_passages(row)

            for passage_index, text in enumerate(passages):
                text = text.strip()

                if not text:
                    continue

                # Deduplicate exact passages.
                normalized = " ".join(
                    text.lower().split()
                )

                if normalized in seen_passages:
                    continue

                seen_passages.add(normalized)

                record = {
                    "id": f"msmarco_xi_{passage_count + 1}",
                    "doc_id": str(
                        row.get(
                            "query_id",
                            f"row_{row_count}"
                        )
                    ),
                    "text": text,
                    "query": query,
                    "answer": answer,
                    "query_id": query_id,
                    "language": LANGUAGE,
                    "source": "ai4bharat/MSMARCO-XI",
                    "passage_index": passage_index,
                }

                passage_file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                passage_count += 1

                if passage_count % 250 == 0:
                    print(
                        f"[STREAM] rows={row_count:,} "
                        f"passages={passage_count:,} "
                        f"queries={query_count:,}"
                    )

                if passage_count >= TARGET_PASSAGES:
                    break

            if passage_count >= TARGET_PASSAGES:
                break

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"Rows scanned     : {row_count:,}")
    print(f"Real passages    : {passage_count:,}")
    print(f"Real queries     : {query_count:,}")
    print(f"Passage file     : {OUT_FILE}")
    print(f"Query file       : {QUERIES_FILE}")
    print()
    print("55 GB full dataset was NOT downloaded.")
    print("=" * 70)


if __name__ == "__main__":
    download_streaming()