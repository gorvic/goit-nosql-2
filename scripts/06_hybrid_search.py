import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from embedding_model import load_model, encode_texts
from pinecone_index import connect, get_index, search_documents, PAPERS_INDEX

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
EMBEDDINGS_DIR = ROOT_DIR / "embeddings"

INPUT_FILE = DATA_DIR / "arxiv_subset.parquet"
UPLOAD_STATISTICS_FILE = EMBEDDINGS_DIR / "pinecone_upload_statistics.json"
OUTPUT_FILE = DATA_DIR / "hybrid_search_results.json"

TOP_K = 5
CANDIDATE_COUNT = 10
RRF_CONSTANTS = (60, 1)

BM25_K1 = 1.5
BM25_B = 0.75

QUERIES = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
]

AUTHOR_QUERY = QUERIES[1]
AUTHOR_NAME = "Yann LeCun"

TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_data():
    df = pd.read_parquet(INPUT_FILE)

    with UPLOAD_STATISTICS_FILE.open(encoding="utf-8") as f:
        upload_statistics = json.load(f)

    signature = upload_statistics["signature"]

    if signature["source_sha256"] != file_hash(INPUT_FILE):
        raise ValueError("Source data does not match the Pinecone index")

    if signature["index"] != PAPERS_INDEX:
        raise ValueError("Unexpected Pinecone index")

    if upload_statistics["total_documents"] != len(df):
        raise ValueError("Document count does not match the upload statistics")

    if not df["arxiv_id"].is_unique:
        raise ValueError("Duplicate document IDs detected")

    print(f"Source: {INPUT_FILE}")
    print(f"Documents: {len(df):,}")
    print(f"Candidate count: {CANDIDATE_COUNT}")
    print(f"Top results: {TOP_K}")
    print(f"RRF constants: {RRF_CONSTANTS}")
    print("Data consistency: OK")

    return df


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())


def build_bm25(df, include_authors=False):
    label = "title + abstract + authors" if include_authors else "title + abstract"

    print(f"\n=== Building BM25 index: {label} ===")

    start = perf_counter()

    texts = df["title"] + " " + df["abstract"]

    if include_authors:
        texts = texts + " " + df["authors"]

    corpus = [tokenize(text) for text in texts]
    token_count = sum(len(tokens) for tokens in corpus)

    model = BM25Okapi(corpus, k1=BM25_K1, b=BM25_B)

    elapsed_seconds = perf_counter() - start

    statistics = {
        "fields": label,
        "documents": len(corpus),
        "vocabulary_size": len(model.idf),
        "total_tokens": token_count,
        "mean_document_length": round(model.avgdl, 4),
        "build_seconds": round(elapsed_seconds, 4),
        "k1": BM25_K1,
        "b": BM25_B,
        "epsilon": model.epsilon,
    }

    for key, value in statistics.items():
        print(f"{key}: {value}")

    return model, statistics


def make_result(paper, rank, score):
    return {
        "rank": rank,
        "score": float(score),
        "arxiv_id": paper["arxiv_id"],
        "title": paper["title"],
        "authors": paper["authors"],
        "category": paper["category"],
        "year": int(paper["year"]),
        "abstract": paper["abstract"],
    }


def bm25_search(model, df, query):
    start = perf_counter()

    tokens = tokenize(query)
    scores = model.get_scores(tokens)
    order = np.argsort(-scores, kind="stable")[:CANDIDATE_COUNT]

    elapsed_ms = (perf_counter() - start) * 1000

    results = [
        make_result(df.iloc[position], rank, scores[position])
        for rank, position in enumerate(order, start=1)
    ]

    return results, elapsed_ms


def vector_search(index, papers, query_vector):
    start = perf_counter()

    response = search_documents(index, query_vector, top_k=CANDIDATE_COUNT)

    elapsed_ms = (perf_counter() - start) * 1000

    results = [
        make_result(papers.loc[hit.id], rank, hit.score)
        for rank, hit in enumerate(response.matches, start=1)
    ]

    return results, elapsed_ms


def reciprocal_rank_fusion(bm25_results, vector_results, k):
    start = perf_counter()

    candidates = {}

    for method, results in (
        ("bm25", bm25_results),
        ("vector", vector_results),
    ):
        for result in results:
            arxiv_id = result["arxiv_id"]

            if arxiv_id not in candidates:
                candidates[arxiv_id] = {
                    **result,
                    "score": 0.0,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "bm25_contribution": 0.0,
                    "vector_rank": None,
                    "vector_score": None,
                    "vector_contribution": 0.0,
                }

            candidate = candidates[arxiv_id]
            contribution = 1.0 / (k + result["rank"])

            candidate[f"{method}_rank"] = result["rank"]
            candidate[f"{method}_score"] = result["score"]
            candidate[f"{method}_contribution"] = contribution
            candidate["score"] += contribution

    results = sorted(
        candidates.values(),
        key=lambda result: (-result["score"], result["arxiv_id"]),
    )

    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    elapsed_ms = (perf_counter() - start) * 1000

    return results, elapsed_ms


def print_results(label, results, elapsed_ms):
    print(f"\n=== {label} ===")
    print(f"Candidates: {len(results)}")
    print(f"Elapsed time: {elapsed_ms:.3f} ms")

    for result in results[:TOP_K]:
        print(f"\n{result['rank']}. {result['title']}")
        print(f"   arXiv ID: {result['arxiv_id']}")
        print(f"   Authors: {result['authors'][:200]}")
        print(f"   Category: {result['category']} | Year: {result['year']}")
        print(f"   Score: {result['score']:.8f}")

        if "bm25_rank" in result:
            print(f"   BM25 rank: {result['bm25_rank']}")
            print(f"   Vector rank: {result['vector_rank']}")
            print(f"   BM25 contribution: {result['bm25_contribution']:.8f}")
            print(f"   Vector contribution: {result['vector_contribution']:.8f}")

        print(f"   Abstract: {result['abstract'][:500]}")


def result_ids(results, limit=None):
    return [result["arxiv_id"] for result in results[:limit]]


def compare_rankings(first, second, limit=TOP_K):
    first_ids = result_ids(first, limit)
    second_ids = result_ids(second, limit)
    overlap = set(first_ids) & set(second_ids)

    return {
        "top_k": limit,
        "overlap": len(overlap),
        "overlap_pct": round(len(overlap) / limit * 100, 2),
        "common_ids": sorted(overlap),
        "top_1_match": bool(first_ids and second_ids and first_ids[0] == second_ids[0]),
        "exact_ranking_match": first_ids == second_ids,
    }


def analyze_hybrid(bm25_results, vector_results, hybrid_results):
    bm25_top = set(result_ids(bm25_results, TOP_K))
    vector_top = set(result_ids(vector_results, TOP_K))
    hybrid_top = set(result_ids(hybrid_results, TOP_K))

    bm25_candidates = set(result_ids(bm25_results))
    vector_candidates = set(result_ids(vector_results))

    promoted_ids = hybrid_top - (bm25_top | vector_top)

    return {
        "candidate_overlap": len(bm25_candidates & vector_candidates),
        "candidate_union": len(bm25_candidates | vector_candidates),
        "bm25_vector_overlap": compare_rankings(bm25_results, vector_results),
        "bm25_hybrid_overlap": compare_rankings(bm25_results, hybrid_results),
        "vector_hybrid_overlap": compare_rankings(vector_results, hybrid_results),
        "hybrid_top_5_in_both_candidate_lists": len(
            hybrid_top & bm25_candidates & vector_candidates
        ),
        "hybrid_top_5_bm25_only": len(
            hybrid_top & (bm25_candidates - vector_candidates)
        ),
        "hybrid_top_5_vector_only": len(
            hybrid_top & (vector_candidates - bm25_candidates)
        ),
        "promoted_documents": [
            result for result in hybrid_results[:TOP_K]
            if result["arxiv_id"] in promoted_ids
        ],
    }


def print_hybrid_analysis(analysis):
    print("\n=== Hybrid ranking analysis ===")
    print(f"Candidate overlap: {analysis['candidate_overlap']}")
    print(f"Candidate union: {analysis['candidate_union']}")

    for key in (
        "bm25_vector_overlap",
        "bm25_hybrid_overlap",
        "vector_hybrid_overlap",
    ):
        print(f"{key}: {analysis[key]['overlap']}/{TOP_K}")

    print(
        "Hybrid results in both candidate lists: "
        f"{analysis['hybrid_top_5_in_both_candidate_lists']}"
    )
    print(f"BM25-only results: {analysis['hybrid_top_5_bm25_only']}")
    print(f"Vector-only results: {analysis['hybrid_top_5_vector_only']}")

    promoted = analysis["promoted_documents"]

    print(f"Promoted documents: {len(promoted)}")

    for result in promoted:
        print(f"  {result['title']}")
        print(f"  BM25 rank: {result['bm25_rank']}")
        print(f"  Vector rank: {result['vector_rank']}")
        print(f"  Hybrid rank: {result['rank']}")


def run_experiments(df, bm25, index, query_embeddings):
    papers = df.set_index("arxiv_id", drop=False)
    experiments = []

    for query, query_vector in zip(QUERIES, query_embeddings):
        print(f"\n{'=' * 80}")
        print(f"Query: {query}")
        print(f"BM25 tokens: {tokenize(query)}")

        bm25_results, bm25_ms = bm25_search(bm25, df, query)
        vector_results, vector_ms = vector_search(index, papers, query_vector)

        print_results("BM25", bm25_results, bm25_ms)
        print_results("VECTOR SEARCH", vector_results, vector_ms)

        experiment = {
            "query": query,
            "bm25_tokens": tokenize(query),
            "bm25": {
                "elapsed_ms": round(bm25_ms, 3),
                "results": bm25_results,
            },
            "vector": {
                "elapsed_ms": round(vector_ms, 3),
                "results": vector_results,
            },
            "hybrid": {},
        }

        for k in RRF_CONSTANTS:
            results, fusion_ms = reciprocal_rank_fusion(
                bm25_results, vector_results, k
            )

            analysis = analyze_hybrid(bm25_results, vector_results, results)

            print_results(f"HYBRID SEARCH / RRF k={k}", results, fusion_ms)
            print_hybrid_analysis(analysis)

            experiment["hybrid"][str(k)] = {
                "k": k,
                "fusion_ms": round(fusion_ms, 3),
                "sequential_search_ms": round(bm25_ms + vector_ms + fusion_ms, 3),
                "results": results,
                "analysis": analysis,
            }

        comparison = compare_rankings(
            experiment["hybrid"]["60"]["results"],
            experiment["hybrid"]["1"]["results"],
        )

        experiment["rrf_comparison"] = comparison

        print("\n=== RRF constant comparison ===")
        print(f"Top-{TOP_K} overlap: {comparison['overlap']}/{TOP_K}")
        print(f"Top-1 match: {comparison['top_1_match']}")
        print(f"Exact ranking match: {comparison['exact_ranking_match']}")

        experiments.append(experiment)

    return experiments


def author_matches(results):
    return [
        {
            "rank": result["rank"],
            "arxiv_id": result["arxiv_id"],
            "title": result["title"],
            "authors": result["authors"],
        }
        for result in results
        if AUTHOR_NAME.casefold() in result["authors"].casefold()
    ]


def run_author_experiment(df, experiments):
    print(f"\n{'=' * 80}")
    print("ADDITIONAL EXPERIMENT: AUTHOR METADATA")

    model, statistics = build_bm25(df, include_authors=True)

    original = next(
        experiment for experiment in experiments
        if experiment["query"] == AUTHOR_QUERY
    )

    bm25_results, bm25_ms = bm25_search(model, df, AUTHOR_QUERY)
    vector_results = original["vector"]["results"]

    matching_papers = df[
        df["authors"].str.contains(AUTHOR_NAME, case=False, regex=False)
    ]

    print(f"\nDocuments containing author name: {len(matching_papers)}")

    print_results("BM25 WITH AUTHORS", bm25_results, bm25_ms)

    result = {
        "query": AUTHOR_QUERY,
        "author_name": AUTHOR_NAME,
        "matching_documents_in_corpus": len(matching_papers),
        "index_statistics": statistics,
        "bm25": {
            "elapsed_ms": round(bm25_ms, 3),
            "results": bm25_results,
        },
        "bm25_comparison": compare_rankings(
            original["bm25"]["results"], bm25_results
        ),
        "author_matches": {
            "bm25_original": author_matches(original["bm25"]["results"][:TOP_K]),
            "bm25_with_authors": author_matches(bm25_results[:TOP_K]),
            "vector": author_matches(vector_results[:TOP_K]),
        },
        "hybrid": {},
    }

    for k in RRF_CONSTANTS:
        results, fusion_ms = reciprocal_rank_fusion(
            bm25_results, vector_results, k
        )

        print_results(f"HYBRID WITH AUTHORS / RRF k={k}", results, fusion_ms)

        result["hybrid"][str(k)] = {
            "fusion_ms": round(fusion_ms, 3),
            "results": results,
            "comparison": compare_rankings(
                original["hybrid"][str(k)]["results"], results
            ),
            "analysis": analyze_hybrid(bm25_results, vector_results, results),
        }

        result["author_matches"][f"hybrid_original_k_{k}"] = author_matches(
            original["hybrid"][str(k)]["results"][:TOP_K]
        )
        result["author_matches"][f"hybrid_with_authors_k_{k}"] = author_matches(
            results[:TOP_K]
        )

    print("\n=== Author metadata comparison ===")
    print(f"BM25 top-{TOP_K} overlap: {result['bm25_comparison']['overlap']}/{TOP_K}")

    for method, matches in result["author_matches"].items():
        print(f"{method}: {len(matches)}/{TOP_K}")

    return result


def summarize_experiments(experiments):
    rows = []

    for experiment in experiments:
        analysis = experiment["hybrid"]["60"]["analysis"]

        rows.append({
            "query": experiment["query"],
            "bm25_ms": experiment["bm25"]["elapsed_ms"],
            "vector_ms": experiment["vector"]["elapsed_ms"],
            "rrf_60_ms": experiment["hybrid"]["60"]["fusion_ms"],
            "rrf_1_ms": experiment["hybrid"]["1"]["fusion_ms"],
            "candidate_overlap": analysis["candidate_overlap"],
            "bm25_vector_top5": analysis["bm25_vector_overlap"]["overlap"],
            "bm25_hybrid_top5": analysis["bm25_hybrid_overlap"]["overlap"],
            "vector_hybrid_top5": analysis["vector_hybrid_overlap"]["overlap"],
            "promoted_k60": len(analysis["promoted_documents"]),
            "promoted_k1": len(
                experiment["hybrid"]["1"]["analysis"]["promoted_documents"]
            ),
            "rrf_top5_overlap": experiment["rrf_comparison"]["overlap"],
        })

    print("\n=== Experiment summary ===")
    print(pd.DataFrame(rows).to_string(index=False))

    return rows


def main():
    df = load_data()
    bm25, bm25_statistics = build_bm25(df)

    model = load_model()

    print("\n=== Query embedding generation ===")

    start = perf_counter()

    query_embeddings = encode_texts(
        model, QUERIES, normalize=True, show_progress=False
    ).astype(np.float32, copy=False)

    query_embedding_ms = (perf_counter() - start) * 1000

    print(f"Queries: {len(QUERIES)}")
    print(f"Embedding generation time: {query_embedding_ms:.3f} ms")

    with connect() as pc, get_index(pc, PAPERS_INDEX) as index:
        experiments = run_experiments(df, bm25, index, query_embeddings)

    author_experiment = run_author_experiment(df, experiments)
    summary = summarize_experiments(experiments)

    output = {
        "configuration": {
            "source_sha256": file_hash(INPUT_FILE),
            "documents": len(df),
            "index": PAPERS_INDEX,
            "top_k": TOP_K,
            "candidate_count": CANDIDATE_COUNT,
            "rrf_constants": list(RRF_CONSTANTS),
            "token_pattern": TOKEN_PATTERN.pattern,
        },
        "bm25_statistics": bm25_statistics,
        "query_embedding_generation_ms": round(query_embedding_ms, 3),
        "experiments": experiments,
        "author_experiment": author_experiment,
        "summary": summary,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
