
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from embedding_model import load_model, encode_texts, normalize_embeddings
from pinecone_index import PAPERS_INDEX, DIMENSION, connect, get_index, search_documents


ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT_DIR / "data" / "arxiv_subset.parquet"
EMBEDDINGS_FILE = ROOT_DIR / "embeddings" / "embeddings.npy"
RAW_EMBEDDINGS_FILE = ROOT_DIR / "embeddings" / "embeddings_raw.npy"
EMBEDDING_STATISTICS_FILE = ROOT_DIR / "embeddings" / "embedding_statistics.json"
UPLOAD_STATISTICS_FILE = ROOT_DIR / "embeddings" / "pinecone_upload_statistics.json"
OUTPUT_FILE = ROOT_DIR / "data" / "search_results.json"

TOP_K = 5
ABSTRACT_MAX_LENGTH = 500

SEMANTIC_QUERY = "teaching machines to recognize objects in pictures"
FILTER_QUERY = "reinforcement learning"

FILTER_A = {"category": {"$eq": "cs.LG"}, "year": {"$gte": 2022, "$lte": 2026}}
FILTER_B = {"year": {"$lt": 2015}}

METRICS = ("cosine", "dot_product", "euclidean")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_data():
    df = pd.read_parquet(INPUT_FILE)
    normalized = np.load(EMBEDDINGS_FILE)
    raw = np.load(RAW_EMBEDDINGS_FILE)

    with EMBEDDING_STATISTICS_FILE.open(encoding="utf-8") as f:
        embedding_stats = json.load(f)

    with UPLOAD_STATISTICS_FILE.open(encoding="utf-8") as f:
        upload_stats = json.load(f)

    source_hash = file_hash(INPUT_FILE)
    signature = upload_stats["signature"]

    if embedding_stats["source_sha256"] != source_hash:
        raise ValueError("Source data has changed. Run 02_embed.py first.")

    if signature["source_sha256"] != source_hash:
        raise ValueError("Pinecone source data is outdated. Run 03_load_to_pinecone.py first.")

    if signature["embeddings_sha256"] != file_hash(EMBEDDINGS_FILE):
        raise ValueError("Pinecone embeddings are outdated. Run 03_load_to_pinecone.py first.")

    for name, vectors in (("normalized", normalized), ("raw", raw)):
        if vectors.shape != (len(df), DIMENSION):
            raise ValueError(f"Invalid {name} embedding shape: {vectors.shape}")

        if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid {name} embeddings")

    if not np.allclose(normalize_embeddings(raw), normalized, atol=1e-6):
        raise ValueError("Raw and normalized embeddings do not match")

    if not df["arxiv_id"].is_unique:
        raise ValueError("Duplicate arXiv IDs detected")

    print(f"Records: {len(df):,}")
    print(f"Normalized embeddings: {normalized.shape}")
    print(f"Raw embeddings: {raw.shape}")
    print("Data consistency: OK")

    return df, normalized, raw


def make_result(paper, rank, score):
    return {
        "rank": rank,
        "score": float(score),
        "arxiv_id": paper["arxiv_id"],
        "title": paper["title"],
        "category": paper["category"],
        "year": int(paper["year"]),
        "authors": paper["authors"],
        "abstract": paper["abstract"][:ABSTRACT_MAX_LENGTH],
    }


def print_results(label, results, elapsed_ms):
    print(f"\n=== {label} ===")
    print(f"Search time: {elapsed_ms:.3f} ms")
    print(f"Results: {len(results)}")

    for result in results:
        print(f"\n{result['rank']}. {result['title']}")
        print(f"   arXiv ID: {result['arxiv_id']}")
        print(f"   Category: {result['category']} | Year: {result['year']}")
        print(f"   Score: {result['score']:.8f}")
        print(f"   Abstract: {result['abstract']}")


def pinecone_search(index, papers, vector, metadata_filter=None):
    start = perf_counter()
    response = search_documents(index, vector, top_k=TOP_K, metadata_filter=metadata_filter)
    elapsed_ms = (perf_counter() - start) * 1000

    results = []

    for rank, hit in enumerate(response.matches, start=1):
        paper = papers.loc[hit.id]
        results.append(make_result(paper, rank, hit.score))

    return results, elapsed_ms


def local_search(df, embeddings, query, metric):
    start = perf_counter()

    if metric == "cosine":
        scores = (embeddings @ query) / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query)
        )
        order = np.argsort(-scores, kind="stable")[:TOP_K]

    elif metric == "dot_product":
        scores = embeddings @ query
        order = np.argsort(-scores, kind="stable")[:TOP_K]

    elif metric == "euclidean":
        scores = np.linalg.norm(embeddings - query, axis=1)
        order = np.argsort(scores, kind="stable")[:TOP_K]

    else:
        raise ValueError(f"Unsupported metric: {metric}")

    elapsed_ms = (perf_counter() - start) * 1000

    results = [
        make_result(df.iloc[position], rank, scores[position])
        for rank, position in enumerate(order, start=1)
    ]

    return results, elapsed_ms


def compare_rankings(label, first, second):
    first_ids = [result["arxiv_id"] for result in first]
    second_ids = [result["arxiv_id"] for result in second]

    overlap = len(set(first_ids) & set(second_ids))

    comparison = {
        "comparison": label,
        "top_1_match": bool(first_ids and second_ids and first_ids[0] == second_ids[0]),
        "top_5_overlap": overlap,
        "overlap_pct": overlap / TOP_K * 100,
        "exact_ranking_match": first_ids == second_ids,
    }

    return comparison


def print_comparisons(comparisons):
    print("\n=== Ranking comparison ===")

    table = pd.DataFrame(comparisons)
    print(table.to_string(index=False))


def run_pinecone_experiments(index, papers, semantic_vector, filter_vector):
    experiments = [
        ("semantic_search", SEMANTIC_QUERY, semantic_vector, None),
        ("reinforcement_learning_unfiltered", FILTER_QUERY, filter_vector, None),
        ("filter_a", FILTER_QUERY, filter_vector, FILTER_A),
        ("filter_b", FILTER_QUERY, filter_vector, FILTER_B),
    ]

    output = {}

    for name, query, vector, metadata_filter in experiments:
        print(f"\nQuery: {query}")
        print(f"Filter: {json.dumps(metadata_filter)}")

        results, elapsed_ms = pinecone_search(index, papers, vector, metadata_filter)
        print_results(name, results, elapsed_ms)

        output[name] = {
            "query": query,
            "filter": metadata_filter,
            "elapsed_ms": round(elapsed_ms, 3),
            "results": results,
        }

    return output


def run_local_experiments(df, normalized, raw, normalized_query, raw_query):
    datasets = {
        "normalized": (normalized, normalized_query),
        "raw": (raw, raw_query),
    }

    output = {}

    for dataset_name, (embeddings, query) in datasets.items():
        output[dataset_name] = {}

        for metric in METRICS:
            results, elapsed_ms = local_search(df, embeddings, query, metric)
            print_results(f"{dataset_name} / {metric}", results, elapsed_ms)

            output[dataset_name][metric] = {
                "elapsed_ms": round(elapsed_ms, 3),
                "results": results,
            }

    return output


def run_comparisons(pinecone_results, local_results):
    comparisons = []

    normalized = local_results["normalized"]
    raw = local_results["raw"]

    comparisons.append(compare_rankings(
        "Pinecone vs normalized cosine",
        pinecone_results["semantic_search"]["results"],
        normalized["cosine"]["results"]
    ))

    for name, dataset in local_results.items():
        for metric in ("dot_product", "euclidean"):
            comparisons.append(compare_rankings(
                f"{name}: cosine vs {metric}",
                dataset["cosine"]["results"],
                dataset[metric]["results"]
            ))

    for metric in METRICS:
        comparisons.append(compare_rankings(
            f"normalized vs raw: {metric}",
            normalized[metric]["results"],
            raw[metric]["results"]
        ))

    print_comparisons(comparisons)

    return comparisons


def main():
    df, normalized, raw = load_data()
    papers = df.set_index("arxiv_id", drop=False)

    print("\n=== Query embedding generation ===")

    model = load_model()

    start = perf_counter()

    raw_queries = encode_texts(
        model, [SEMANTIC_QUERY, FILTER_QUERY],
        normalize=False, show_progress=False
    ).astype(np.float32, copy=False)

    normalized_queries = normalize_embeddings(raw_queries)
    embedding_elapsed_ms = (perf_counter() - start) * 1000

    print(f"Queries: {len(raw_queries)}")
    print(f"Embedding generation time: {embedding_elapsed_ms:.3f} ms")

    for query, raw_vector, normalized_vector in zip(
        (SEMANTIC_QUERY, FILTER_QUERY), raw_queries, normalized_queries
    ):
        print(f"\nQuery: {query}")
        print(f"Raw norm: {np.linalg.norm(raw_vector):.8f}")
        print(f"Normalized norm: {np.linalg.norm(normalized_vector):.8f}")

    with connect() as pc, get_index(pc, PAPERS_INDEX) as index:
        pinecone_results = run_pinecone_experiments(
            index, papers, normalized_queries[0], normalized_queries[1]
        )

    local_results = run_local_experiments(
        df, normalized, raw, normalized_queries[0], raw_queries[0]
    )

    comparisons = run_comparisons(pinecone_results, local_results)

    output = {
        "index": PAPERS_INDEX,
        "records": len(df),
        "dimension": DIMENSION,
        "top_k": TOP_K,
        "query_embedding_generation_ms": round(embedding_elapsed_ms, 3),
        "queries": [
            {
                "text": query,
                "raw_norm": float(np.linalg.norm(raw_vector)),
                "normalized_norm": float(np.linalg.norm(normalized_vector)),
            }
            for query, raw_vector, normalized_vector in zip(
                (SEMANTIC_QUERY, FILTER_QUERY), raw_queries, normalized_queries
            )
        ],
        "pinecone": pinecone_results,
        "local": local_results,
        "comparisons": comparisons,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
