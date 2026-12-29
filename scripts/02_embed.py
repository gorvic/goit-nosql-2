
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from tqdm import tqdm

from embedding_model import (
    MODEL_NAME, MAX_SEQ_LENGTH, EMBEDDING_DIM, BATCH_SIZE,
    load_model, encode_texts, normalize_embeddings
)


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT_DIR / "data" / "arxiv_subset.parquet"

OUTPUT_DIR = ROOT_DIR / "embeddings"
OUTPUT_FILE = OUTPUT_DIR / "embeddings.npy"
RAW_OUTPUT_FILE = OUTPUT_DIR / "embeddings_raw.npy"
STATISTICS_FILE = OUTPUT_DIR / "embedding_statistics.json"


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect_token_lengths(model, texts):
    lengths = []

    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="Analyzing token lengths"):
        batch = texts[start:start + BATCH_SIZE]
        encoded = model.tokenizer(
            batch, truncation=False, padding=False,
            return_length=True, verbose=False
        )
        lengths.extend(encoded["length"])

    lengths = np.asarray(lengths)
    truncated = lengths > MAX_SEQ_LENGTH
    lost_tokens = np.maximum(lengths - MAX_SEQ_LENGTH, 0)

    return {
        "count": len(lengths),
        "min": int(lengths.min()),
        "max": int(lengths.max()),
        "mean": round(float(lengths.mean()), 2),
        "median": float(np.median(lengths)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "truncated_records": int(truncated.sum()),
        "truncated_records_pct": round(float(truncated.mean() * 100), 4),
        "total_tokens": int(lengths.sum()),
        "lost_tokens": int(lost_tokens.sum()),
        "lost_tokens_pct": round(float(lost_tokens.sum() / lengths.sum() * 100), 4),
    }


def embedding_statistics(embeddings):
    norms = np.linalg.norm(embeddings, axis=1)

    return {
        "count": embeddings.shape[0],
        "dimension": embeddings.shape[1],
        "dtype": str(embeddings.dtype),
        "first_vector_norm": float(norms[0]),
        "min_norm": float(norms.min()),
        "max_norm": float(norms.max()),
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std()),
        "size_mib": round(embeddings.nbytes / 1024**2, 2),
    }


def print_statistics(title, statistics):
    print(f"\n=== {title} ===")

    for name, value in statistics.items():
        if isinstance(value, float):
            print(f"{name:30s} {value:>16,.6f}")
        elif isinstance(value, int):
            print(f"{name:30s} {value:>16,}")
        else:
            print(f"{name:30s} {value:>16}")


def validate_embeddings(raw, normalized, expected_count):
    expected_shape = (expected_count, EMBEDDING_DIM)

    for name, embeddings in (("Raw", raw), ("Normalized", normalized)):
        if embeddings.shape != expected_shape:
            raise ValueError(f"{name} embeddings have unexpected shape: {embeddings.shape}")

        if embeddings.dtype != np.float32:
            raise ValueError(f"{name} embeddings have unexpected dtype: {embeddings.dtype}")

        if not np.isfinite(embeddings).all():
            raise ValueError(f"{name} embeddings contain non-finite values")

    norms = np.linalg.norm(normalized, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-6):
        raise ValueError("Embeddings are not properly normalized")


def main():
    parser = argparse.ArgumentParser(description="Generate SPECTER2 embeddings")
    parser.add_argument("--force", action="store_true", help="Rebuild existing embeddings")
    args = parser.parse_args()

    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Run 01_prepare_data.py first: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_FILE)
    source_hash = file_hash(INPUT_FILE)

    print(f"Source: {INPUT_FILE}")
    print(f"Records: {len(df):,}")

    # Reuse embeddings only if the source and model configuration match.
    if not args.force and all(
        path.is_file() for path in (OUTPUT_FILE, RAW_OUTPUT_FILE, STATISTICS_FILE)
    ):
        with STATISTICS_FILE.open(encoding="utf-8") as f:
            statistics = json.load(f)

        if (
            statistics.get("source_sha256") == source_hash
            and statistics.get("model") == MODEL_NAME
            and statistics.get("pooling") == "cls"
            and statistics.get("max_seq_length") == MAX_SEQ_LENGTH
        ):
            raw = np.load(RAW_OUTPUT_FILE)
            normalized = np.load(OUTPUT_FILE)

            validate_embeddings(raw, normalized, len(df))

            print("Using existing embeddings")
            print_statistics("Token length statistics", statistics["tokens"])
            print_statistics("Raw embeddings", statistics["raw_embeddings"])
            print_statistics("Normalized embeddings", statistics["normalized_embeddings"])
            return

        print("Source or model configuration has changed. Rebuilding embeddings.")

    texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

    model = load_model()

    token_stats = inspect_token_lengths(model, texts)
    print_statistics("Token length statistics", token_stats)

    print("\nGenerating embeddings...")
    start = perf_counter()

    raw = encode_texts(model, texts, normalize=False).astype(np.float32, copy=False)
    normalized = normalize_embeddings(raw)

    elapsed = perf_counter() - start

    validate_embeddings(raw, normalized, len(df))

    raw_stats = embedding_statistics(raw)
    normalized_stats = embedding_statistics(normalized)

    np.save(RAW_OUTPUT_FILE, raw)
    np.save(OUTPUT_FILE, normalized)

    statistics = {
        "source_sha256": source_hash,
        "model": MODEL_NAME,
        "pooling": "cls",
        "max_seq_length": MAX_SEQ_LENGTH,
        "device": str(model.device),
        "elapsed_seconds": round(elapsed, 2),
        "records_per_second": round(len(df) / elapsed, 2),
        "tokens": token_stats,
        "raw_embeddings": raw_stats,
        "normalized_embeddings": normalized_stats,
    }

    with STATISTICS_FILE.open("w", encoding="utf-8") as f:
        json.dump(statistics, f, indent=2)

    print_statistics("Raw embeddings", raw_stats)
    print_statistics("Normalized embeddings", normalized_stats)

    print("\n=== Performance ===")
    print(f"Device: {model.device}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Throughput: {len(df) / elapsed:.2f} records/sec")

    print(f"\nRaw embeddings saved to: {RAW_OUTPUT_FILE}")
    print(f"Normalized embeddings saved to: {OUTPUT_FILE}")
    print(f"Statistics saved to: {STATISTICS_FILE}")


if __name__ == "__main__":
    main()
