import json
import os
import re

INPUT_FILE = "data/msmarco_xi_50_50.jsonl"
OUTPUT_FILE = "data/chunks_all.json"

TARGET_CHUNKS = 10000


# =========================================================
# BASIC HELPERS
# =========================================================

def clean(text):
    return " ".join(
        str(text or "").split()
    ).strip()


def words(text):
    return clean(text).split()


# =========================================================
# 1. FIXED CHUNKING
# =========================================================

def fixed_chunks(
    text,
    size=80,
    overlap=20
):
    tokens = words(text)

    if not tokens:
        return []

    result = []

    step = size - overlap

    for start in range(
        0,
        len(tokens),
        step
    ):
        chunk = tokens[
            start:start + size
        ]

        if not chunk:
            break

        result.append(
            " ".join(chunk)
        )

        if start + size >= len(tokens):
            break

    return result


# =========================================================
# 2. SENTENCE CHUNKING
# =========================================================

def sentence_chunks(text):
    text = clean(text)

    if not text:
        return []

    sentences = re.split(
        r"(?<=[.!?।])\s+",
        text
    )

    return [
        s.strip()
        for s in sentences
        if s.strip()
    ]


# =========================================================
# 3. SEMANTIC-STYLE CHUNKING
# =========================================================

def semantic_chunks(
    text,
    max_words=100
):
    sentences = sentence_chunks(text)

    if not sentences:
        return []

    result = []

    current = []
    current_words = 0

    for sentence in sentences:

        count = len(
            words(sentence)
        )

        if (
            current
            and
            current_words + count > max_words
        ):
            result.append(
                " ".join(current)
            )

            current = []
            current_words = 0

        current.append(sentence)
        current_words += count

    if current:
        result.append(
            " ".join(current)
        )

    return result


# =========================================================
# 4. METADATA-AWARE CHUNKING
# =========================================================

def metadata_chunks(record):

    passage = clean(
        record.get("passage")
    )

    if not passage:
        return []

    language = record.get(
        "language",
        "unknown"
    )

    query_id = record.get(
        "query_id",
        "unknown"
    )

    query = clean(
        record.get("query")
    )

    # Keep useful retrieval metadata inside the chunk.
    text = (
        f"[language={language}] "
        f"[query_id={query_id}] "
        f"[query={query}] "
        f"{passage}"
    )

    return [text]


# =========================================================
# CHUNK OBJECT
# =========================================================

def make_chunk(
    record,
    text,
    strategy,
    index
):

    language = record.get(
        "language",
        "unknown"
    )

    return {
        "chunk_id": (
            f"{record['id']}_"
            f"{strategy}_"
            f"{index}"
        ),

        "doc_id": str(
            record.get(
                "query_id",
                record["id"]
            )
        ),

        "text": clean(text),

        "strategy": strategy,

        "metadata": {
            "source_doc":
                "ai4bharat/MSMARCO-XI",

            "title":
                f"MSMARCO-XI "
                f"{language.upper()} "
                f"query "
                f"{record.get('query_id', '')}",

            "language":
                language,

            "query_id":
                record.get("query_id"),

            "query":
                clean(
                    record.get("query")
                ),

            "is_selected":
                record.get(
                    "is_selected",
                    0
                ),
        },
    }


# =========================================================
# MAIN INGESTION
# =========================================================

def ingest():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Missing: {INPUT_FILE}"
        )

    print("=" * 70)
    print("MSMARCO-XI 50/50 REAL INGESTION")
    print("=" * 70)

    chunks = []

    counts = {
        "fixed": 0,
        "sentence": 0,
        "semantic": 0,
        "metadata": 0,
    }

    language_counts = {
        "en": 0,
        "hi": 0,
    }

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1
        ):

            if not line.strip():
                continue

            record = json.loads(line)

            language = record.get(
                "language",
                "unknown"
            )

            if language in language_counts:
                language_counts[
                    language
                ] += 1

            passage = clean(
                record.get("passage")
            )

            if not passage:
                continue

            strategies = {
                "fixed":
                    fixed_chunks(passage),

                "sentence":
                    sentence_chunks(passage),

                "semantic":
                    semantic_chunks(passage),

                "metadata":
                    metadata_chunks(record),
            }

            for strategy, pieces in strategies.items():

                for index, piece in enumerate(
                    pieces
                ):

                    piece = clean(piece)

                    if not piece:
                        continue

                    chunk = make_chunk(
                        record,
                        piece,
                        strategy,
                        index
                    )

                    chunks.append(chunk)

                    counts[
                        strategy
                    ] += 1

            if line_number % 250 == 0:

                print(
                    f"Records: {line_number:,} | "
                    f"Chunks: {len(chunks):,}"
                )

    # =====================================================
    # SAVE
    # =====================================================

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            chunks,
            f,
            ensure_ascii=False
        )

    print()
    print("=" * 70)
    print("INGESTION COMPLETE")
    print("=" * 70)

    print(
        f"English records : "
        f"{language_counts['en']:,}"
    )

    print(
        f"Hindi records   : "
        f"{language_counts['hi']:,}"
    )

    print()

    for strategy, count in counts.items():

        print(
            f"{strategy.capitalize():<12}: "
            f"{count:,}"
        )

    print()

    print(
        f"TOTAL CHUNKS    : "
        f"{len(chunks):,}"
    )

    print(
        f"TARGET          : "
        f"{TARGET_CHUNKS:,}"
    )

    if len(chunks) >= TARGET_CHUNKS:

        print(
            "STATUS          : ✅ TARGET REACHED"
        )

    else:

        print(
            "STATUS          : ⚠️ BELOW TARGET"
        )

    print()
    print(
        f"Output: {OUTPUT_FILE}"
    )

    print("=" * 70)


if __name__ == "__main__":
    ingest()