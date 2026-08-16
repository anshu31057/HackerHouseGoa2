import json
import os
import random

ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

INPUT_FILE = os.path.join(
    ROOT,
    "data",
    "chunks_all.json"
)

OUTPUT_FILE = os.path.join(
    ROOT,
    "data",
    "chunks_all.json"
)

TARGET_PER_LANGUAGE = 5000

random.seed(42)


def get_language(chunk):
    metadata = chunk.get("metadata", {})

    language = metadata.get(
        "language",
        ""
    )

    if language:
        return language.lower()

    return chunk.get(
        "language",
        ""
    ).lower()


def main():

    print("=" * 70)
    print("CREATING BALANCED 10K DATASET")
    print("=" * 70)

    print("\nLoading existing chunks...")

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        chunks = json.load(f)

    print(
        f"Total input chunks: {len(chunks):,}"
    )

    english = []
    hindi = []

    for chunk in chunks:

        language = get_language(chunk)

        if language in (
            "en",
            "eng",
            "english"
        ):
            english.append(chunk)

        elif language in (
            "hi",
            "hin",
            "hindi"
        ):
            hindi.append(chunk)

    print(
        f"English available: {len(english):,}"
    )

    print(
        f"Hindi available:   {len(hindi):,}"
    )

    if len(english) < TARGET_PER_LANGUAGE:
        raise RuntimeError(
            f"Only {len(english)} English chunks available."
        )

    if len(hindi) < TARGET_PER_LANGUAGE:
        raise RuntimeError(
            f"Only {len(hindi)} Hindi chunks available."
        )

    # Deterministic random selection
    random.shuffle(english)
    random.shuffle(hindi)

    selected_english = english[
        :TARGET_PER_LANGUAGE
    ]

    selected_hindi = hindi[
        :TARGET_PER_LANGUAGE
    ]

    balanced = (
        selected_english
        + selected_hindi
    )

    # Shuffle final dataset
    random.shuffle(balanced)

    # Re-number chunks so IDs remain unique
    for i, chunk in enumerate(
        balanced,
        start=1
    ):

        chunk["chunk_id"] = (
            f"msmarco_xi_{i:05d}"
        )

    # Backup original file
    backup_file = os.path.join(
        ROOT,
        "data",
        "chunks_all_29337_backup.json"
    )

    if not os.path.exists(
        backup_file
    ):

        with open(
            backup_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                chunks,
                f,
                ensure_ascii=False
            )

        print(
            "\nOriginal dataset backed up:"
        )

        print(
            backup_file
        )

    # Write balanced dataset
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            balanced,
            f,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("BALANCED DATASET READY")
    print("=" * 70)

    print(
        f"Total chunks : {len(balanced):,}"
    )

    print(
        "English      : 5,000"
    )

    print(
        "Hindi        : 5,000"
    )

    print(
        f"Output       : {OUTPUT_FILE}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()