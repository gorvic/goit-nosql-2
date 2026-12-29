
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from pinecone_index import (
    PAPERS_INDEX, VECTOR_FIELD, DIMENSION, METRIC, NAMESPACE,
    BATCH_SIZE, connect, get_index, get_vector_count,
    get_document_ids, upsert_documents, delete_documents,
    wait_for_documents
)


ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT_DIR / "data" / "arxiv_subset.parquet"
EMBEDDINGS_FILE = ROOT_DIR / "embeddings" / "embeddings.npy"
EMBEDDING_STATISTICS_FILE = ROOT_DIR / "embeddings" / "embedding_statistics.json"
UPLOAD_STATISTICS_FILE = ROOT_DIR / "embeddings" / "pinecone_upload_statistics.json"

ABSTRACT_MAX_LENGTH = 500
AUTHORS_MAX_LENGTH = 200
METADATA_MAX_BYTES = 40 * 1024
DOCUMENT_FORMAT_VERSION = 1


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_data():
    for path in (INPUT_FILE, EMBEDDINGS_FILE, EMBEDDING_STATISTICS_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    df = pd.read_parquet(INPUT_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)

    with EMBEDDING_STATISTICS_FILE.open(encoding="utf-8") as f:
        statistics = json.load(f)

    source_hash = file_hash(INPUT_FILE)

    if statistics.get("source_sha256") != source_hash:
        raise ValueError("Source data has changed. Run 02_embed.py first.")

    if embeddings.shape != (len(df), DIMENSION):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    if embeddings.dtype != np.float32:
        raise ValueError(f"Unexpected embedding dtype: {embeddings.dtype}")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values")

    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-6):
        raise ValueError("Embeddings are not normalized")

    if not df["arxiv_id"].is_unique:
        raise ValueError("Duplicate arXiv IDs detected")

    if df.isna().any().any():
        raise ValueError("Source data contains missing values")

    return df, embeddings, source_hash


def prepare_documents(df, embeddings):
    documents = []
    metadata_sizes = []

    for paper, embedding in zip(df.itertuples(index=False), embeddings, strict=True):
        metadata = {
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "abstract": paper.abstract[:ABSTRACT_MAX_LENGTH],
            "authors": paper.authors[:AUTHORS_MAX_LENGTH],
            "year": int(paper.year),
            "category": paper.category,
            "categories": paper.categories.split(),
        }

        metadata_size = len(json.dumps(metadata, ensure_ascii=False).encode("utf-8"))

        if metadata_size > METADATA_MAX_BYTES:
            raise ValueError(f"Metadata size limit exceeded: {paper.arxiv_id}")

        metadata_sizes.append(metadata_size)

        documents.append({
            "_id": paper.arxiv_id,
            VECTOR_FIELD: embedding.tolist(),
            **metadata,
        })

    print("\n=== Metadata statistics ===")
    print(f"Minimum size: {min(metadata_sizes):,} bytes")
    print(f"Maximum size: {max(metadata_sizes):,} bytes")
    print(f"Average size: {np.mean(metadata_sizes):,.2f} bytes")
    print(f"Total size: {sum(metadata_sizes) / 1024**2:.2f} MiB")
    print(f"Abstract limit: {ABSTRACT_MAX_LENGTH} characters")
    print(f"Authors limit: {AUTHORS_MAX_LENGTH} characters")

    return documents, metadata_sizes


def get_upload_signature(source_hash, index_host):
    return {
        "index": PAPERS_INDEX,
        "host": index_host,
        "namespace": NAMESPACE,
        "dimension": DIMENSION,
        "metric": METRIC,
        "source_sha256": source_hash,
        "embeddings_sha256": file_hash(EMBEDDINGS_FILE),
        "document_format_version": DOCUMENT_FORMAT_VERSION,
        "abstract_max_length": ABSTRACT_MAX_LENGTH,
        "authors_max_length": AUTHORS_MAX_LENGTH,
    }


def upload_is_current(signature):
    if not UPLOAD_STATISTICS_FILE.is_file():
        return False

    with UPLOAD_STATISTICS_FILE.open(encoding="utf-8") as f:
        statistics = json.load(f)

    return statistics.get("signature") == signature


def main():
    parser = argparse.ArgumentParser(description="Load arXiv embeddings into Pinecone")
    parser.add_argument("--force", action="store_true", help="Upload all documents again")
    args = parser.parse_args()

    df, embeddings, source_hash = load_data()

    expected_ids = set(df["arxiv_id"])

    print(f"Source: {INPUT_FILE}")
    print(f"Embeddings: {EMBEDDINGS_FILE}")
    print(f"Records: {len(df):,}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Batch size: {BATCH_SIZE}")

    with connect() as pc, get_index(pc, PAPERS_INDEX, create=True) as index:
        info = pc.indexes.describe(PAPERS_INDEX)
        signature = get_upload_signature(source_hash, info.host)

        current_count = get_vector_count(index)
        current_ids = get_document_ids(index) if current_count else set()

        print(f"\nExisting documents: {current_count:,}")

        missing_ids = expected_ids - current_ids
        obsolete_ids = current_ids - expected_ids

        print(f"Missing documents: {len(missing_ids):,}")
        print(f"Obsolete documents: {len(obsolete_ids):,}")

        current_upload = upload_is_current(signature)

        if not args.force and current_upload and current_ids == expected_ids:
            print("\nIndex is up to date. Upload skipped.")
            return

        if args.force or not current_upload:
            upload_ids = expected_ids
        else:
            upload_ids = missing_ids

        documents, metadata_sizes = prepare_documents(df, embeddings)
        upload_batch = [doc for doc in documents if doc["_id"] in upload_ids]

        print(f"\nDocuments to upload: {len(upload_batch):,}")
        print(f"Documents to delete: {len(obsolete_ids):,}")

        start = perf_counter()

        # Invalidate the previous upload state before modifying the index.
        UPLOAD_STATISTICS_FILE.unlink(missing_ok=True)

        if upload_batch:
            upsert_documents(index, upload_batch)

        upload_elapsed = perf_counter() - start

        if obsolete_ids:
            delete_documents(index, obsolete_ids)

        wait_for_documents(index, expected_ids)

        elapsed = perf_counter() - start
        final_count = get_vector_count(index)

        statistics = {
            "signature": signature,
            "total_documents": final_count,
            "uploaded_documents": len(upload_batch),
            "deleted_documents": len(obsolete_ids),
            "batch_size": BATCH_SIZE,
            "upload_seconds": round(upload_elapsed, 2),
            "elapsed_seconds": round(elapsed, 2),
            "embedding_size_mib": round(embeddings.nbytes / 1024**2, 2),
            "metadata_size_mib": round(sum(metadata_sizes) / 1024**2, 2),
            "metadata_max_bytes": max(metadata_sizes),
            "metadata_mean_bytes": round(float(np.mean(metadata_sizes)), 2),
        }

        with UPLOAD_STATISTICS_FILE.open("w", encoding="utf-8") as f:
            json.dump(statistics, f, indent=2)

        print("\n=== Upload results ===")
        print(f"Total indexed documents: {final_count:,}")
        print(f"Uploaded documents: {len(upload_batch):,}")
        print(f"Deleted documents: {len(obsolete_ids):,}")
        print(f"Upload time: {upload_elapsed:.2f} seconds")
        print(f"Total synchronization time: {elapsed:.2f} seconds")

        if upload_batch and upload_elapsed > 0:
            print(f"Throughput: {len(upload_batch) / upload_elapsed:.2f} documents/sec")

        print(f"\nStatistics saved to: {UPLOAD_STATISTICS_FILE}")


if __name__ == "__main__":
    main()
