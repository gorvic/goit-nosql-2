import argparse
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import nltk
import numpy as np
import pandas as pd
from nltk.tokenize import PunktTokenizer

from embedding_model import load_model, encode_texts, MAX_SEQ_LENGTH
from pinecone_index import (
    FIXED_CHUNKS_INDEX, SEMANTIC_CHUNKS_INDEX, DIMENSION,
    connect, get_index, get_document_ids, upsert_documents,
    delete_documents, wait_for_documents, search_documents,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
EMBEDDINGS_DIR = ROOT_DIR / "embeddings"
NLTK_DIR = DATA_DIR / "cache" / "nltk"

INPUT_FILE = DATA_DIR / "arxiv_subset.parquet"
EMBEDDINGS_FILE = EMBEDDINGS_DIR / "embeddings.npy"
EMBEDDING_STATISTICS_FILE = EMBEDDINGS_DIR / "embedding_statistics.json"
STATISTICS_FILE = EMBEDDINGS_DIR / "chunking_statistics.json"
UPLOAD_STATISTICS_FILE = EMBEDDINGS_DIR / "chunking_upload_statistics.json"
OUTPUT_FILE = DATA_DIR / "chunking_results.json"

DOCUMENT_COUNT = 30
CHUNK_SIZE = 100
CHUNK_OVERLAP = 20
TOP_K = 5
METADATA_MAX_BYTES = 40 * 1024
FORMAT_VERSION = 1

STRATEGIES = {
    "fixed": FIXED_CHUNKS_INDEX,
    "semantic": SEMANTIC_CHUNKS_INDEX,
}

QUERIES = [
    {
        "type": "general_topic",
        "target": "1512.08505",
        "text": "Geometric representation of random fibrous porous materials",
    },
    {
        "type": "natural_language",
        "target": "2411.13631",
        "text": "Creating images from new camera angles using only a few photographs of a scene",
    },
    {
        "type": "specific_method",
        "target": "2407.16278",
        "text": "Separating robot path control from real-time trajectory modulation in teleoperation",
    },
    {
        "type": "numerical_result",
        "target": "2501.02338",
        "text": "ChatGPT solving 39.67 percent of 188 programming problems across 19 languages",
    },
    {
        "type": "late_information",
        "target": "2506.12785",
        "text": "Detecting transient signals in offshore arc detection using temporal attention pooling",
        "evidence": "offshore arc detection",
    },
    {
        "type": "late_experimental_result",
        "target": "2512.20543",
        "text": "Hydrogen 2S-6P transition frequency measurement with 430 Hz statistical uncertainty and Doppler shift suppression",
        "evidence": "430 Hz",
    },
]


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_data():
    df = pd.read_parquet(INPUT_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)
    statistics = read_json(EMBEDDING_STATISTICS_FILE)
    source_hash = file_hash(INPUT_FILE)

    if statistics.get("source_sha256") != source_hash:
        raise ValueError("Source data has changed. Run 02_embed.py first.")

    if embeddings.shape != (len(df), DIMENSION):
        raise ValueError(f"Invalid embedding shape: {embeddings.shape}")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid source embeddings")

    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-6):
        raise ValueError("Source embeddings are not normalized")

    df["word_count"] = df["abstract"].str.split().str.len()
    papers = df.nlargest(DOCUMENT_COUNT, "word_count").copy()
    baseline_embeddings = embeddings[papers.index.to_numpy()]

    missing_targets = {q["target"] for q in QUERIES} - set(papers["arxiv_id"])
    if missing_targets:
        raise ValueError(f"Missing target documents: {sorted(missing_targets)}")

    print(f"Source documents: {len(df):,}")
    print(f"Selected documents: {len(papers)}")
    print(f"Selected words: {papers['word_count'].sum():,}")
    print(f"Minimum abstract length: {papers['word_count'].min()}")
    print(f"Maximum abstract length: {papers['word_count'].max()}")

    return papers.reset_index(drop=True), baseline_embeddings, source_hash


def load_sentence_tokenizer():
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    nltk.data.path.insert(0, str(NLTK_DIR))

    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
    except LookupError:
        print("Downloading NLTK Punkt tokenizer...")
        nltk.download("punkt_tab", download_dir=str(NLTK_DIR), raise_on_error=True)

    return PunktTokenizer("english")


def fixed_chunks(text):
    words = list(re.finditer(r"\S+", text))
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), step):
        end = min(start + CHUNK_SIZE, len(words))
        char_start = words[start].start()
        char_end = words[end - 1].end()

        chunks.append({
            "text": text[char_start:char_end],
            "start": char_start,
            "end": char_end,
        })

        if end == len(words):
            break

    return chunks


def semantic_chunks(text, tokenizer):
    sentences = list(tokenizer.span_tokenize(text))
    chunks = []
    current_start = None
    current_end = None
    current_words = 0

    for start, end in sentences:
        sentence_words = len(text[start:end].split())

        if current_start is not None and current_words + sentence_words > CHUNK_SIZE:
            chunks.append({
                "text": text[current_start:current_end],
                "start": current_start,
                "end": current_end,
            })
            current_start = None
            current_words = 0

        if current_start is None:
            current_start = start

        current_end = end
        current_words += sentence_words

    if current_start is not None:
        chunks.append({
            "text": text[current_start:current_end],
            "start": current_start,
            "end": current_end,
        })

    return chunks


def count_sentence_splits(chunks, sentences):
    boundaries = {
        position
        for chunk in chunks
        for position in (chunk["start"], chunk["end"])
    }

    return sum(
        any(start < position < end for start, end in sentences)
        for position in boundaries
    )


def count_tokens(model, texts):
    result = []

    for start in range(0, len(texts), 128):
        encoded = model.tokenizer(
            texts[start:start + 128],
            truncation=False,
            padding=False,
            return_length=True,
            verbose=False,
        )
        result.extend(encoded["length"])

    return np.asarray(result, dtype=np.int32)


def prepare_chunks(papers, strategy, tokenizer, model):
    records = []
    split_boundaries = 0

    for paper in papers.itertuples(index=False):
        sentences = list(tokenizer.span_tokenize(paper.abstract))

        if strategy == "fixed":
            chunks = fixed_chunks(paper.abstract)
        else:
            chunks = semantic_chunks(paper.abstract, tokenizer)

        split_boundaries += count_sentence_splits(chunks, sentences)

        for index, chunk in enumerate(chunks):
            records.append({
                "chunk_id": f"{paper.arxiv_id}_chunk_{index:03d}",
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "chunk": chunk["text"],
                "chunk_index": index,
                "chunk_count": len(chunks),
                "word_count": len(chunk["text"].split()),
                "char_start": chunk["start"],
                "char_end": chunk["end"],
                "year": int(paper.year),
                "category": paper.category,
                "categories": paper.categories,
            })

    df = pd.DataFrame(records)
    texts = (df["title"] + " [SEP] " + df["chunk"]).tolist()
    df["token_count"] = count_tokens(model, texts)

    return df, texts, split_boundaries


def length_statistics(values):
    values = np.asarray(values)

    return {
        "min": int(values.min()),
        "max": int(values.max()),
        "mean": round(float(values.mean()), 4),
        "median": float(np.median(values)),
        "total": int(values.sum()),
    }


def get_chunk_statistics(df, papers, split_boundaries, elapsed_seconds):
    source_words = int(papers["word_count"].sum())
    chunk_words = int(df["word_count"].sum())
    duplicate_words = chunk_words - source_words
    lost_tokens = np.maximum(df["token_count"].to_numpy() - MAX_SEQ_LENGTH, 0)

    return {
        "source_documents": len(papers),
        "total_chunks": len(df),
        "mean_chunks_per_document": round(len(df) / len(papers), 4),
        "words": length_statistics(df["word_count"]),
        "tokens": length_statistics(df["token_count"]),
        "source_words": source_words,
        "chunk_words": chunk_words,
        "duplicate_words": duplicate_words,
        "text_duplication_pct": round(duplicate_words / source_words * 100, 4),
        "split_sentence_boundaries": split_boundaries,
        "oversized_chunks": int((df["word_count"] > CHUNK_SIZE).sum()),
        "truncated_chunks": int((df["token_count"] > MAX_SEQ_LENGTH).sum()),
        "lost_tokens": int(lost_tokens.sum()),
        "embedding_generation_seconds": round(elapsed_seconds, 4),
        "embeddings_size_mib": round(len(df) * DIMENSION * 4 / 1024 ** 2, 4),
    }


def print_chunk_statistics(strategy, statistics):
    print(f"\n=== {strategy.upper()} chunking statistics ===")

    for key, value in statistics.items():
        if isinstance(value, dict):
            print(f"\n{key}:")
            for name, number in value.items():
                print(f"  {name}: {number}")
        else:
            print(f"{key}: {value}")


def get_cache_signature(source_hash):
    return {
        "source_sha256": source_hash,
        "format_version": FORMAT_VERSION,
        "document_count": DOCUMENT_COUNT,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "model": "allenai/specter2_base",
        "pooling": "cls",
        "dimension": DIMENSION,
        "max_seq_length": MAX_SEQ_LENGTH,
        "sentence_tokenizer": "punkt_tab/english",
        "nltk_version": nltk.__version__,
    }


def validate_chunk_embeddings(df, embeddings):
    if embeddings.shape != (len(df), DIMENSION):
        raise ValueError(f"Invalid chunk embedding shape: {embeddings.shape}")

    if embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError("Invalid chunk embeddings")

    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-6):
        raise ValueError("Chunk embeddings are not normalized")

    if not df["chunk_id"].is_unique:
        raise ValueError("Duplicate chunk IDs detected")


def build_or_load_chunks(papers, strategy, tokenizer, model, signature, force):
    data_file = DATA_DIR / f"arxiv_chunks_{strategy}.parquet"
    embeddings_file = EMBEDDINGS_DIR / f"chunks_{strategy}.npy"

    all_statistics = read_json(STATISTICS_FILE)
    cached = all_statistics.get(strategy, {})

    if (
        not force
        and data_file.exists()
        and embeddings_file.exists()
        and cached.get("signature") == signature
        and cached.get("data_sha256") == file_hash(data_file)
        and cached.get("embeddings_sha256") == file_hash(embeddings_file)
    ):
        print(f"\nReusing cached {strategy} chunks and embeddings")
        df = pd.read_parquet(data_file)
        embeddings = np.load(embeddings_file)
        validate_chunk_embeddings(df, embeddings)
        print_chunk_statistics(strategy, cached["statistics"])
        return df, embeddings, cached["statistics"]

    print(f"\nPreparing {strategy} chunks...")
    df, texts, split_boundaries = prepare_chunks(papers, strategy, tokenizer, model)

    print(f"Chunks: {len(df)}")
    print("Generating chunk embeddings...")

    start = perf_counter()
    embeddings = encode_texts(model, texts, normalize=True).astype(np.float32, copy=False)
    elapsed_seconds = perf_counter() - start

    validate_chunk_embeddings(df, embeddings)

    statistics = get_chunk_statistics(df, papers, split_boundaries, elapsed_seconds)

    df.to_parquet(data_file, index=False)
    np.save(embeddings_file, embeddings)

    all_statistics[strategy] = {
        "signature": signature,
        "data_sha256": file_hash(data_file),
        "embeddings_sha256": file_hash(embeddings_file),
        "statistics": statistics,
    }

    write_json(STATISTICS_FILE, all_statistics)
    print_chunk_statistics(strategy, statistics)

    return df, embeddings, statistics


def prepare_documents(df, embeddings):
    documents = []

    for row, embedding in zip(df.itertuples(index=False), embeddings):
        metadata = {
            "arxiv_id": row.arxiv_id,
            "title": row.title,
            "chunk": row.chunk,
            "chunk_index": int(row.chunk_index),
            "chunk_count": int(row.chunk_count),
            "word_count": int(row.word_count),
            "token_count": int(row.token_count),
            "char_start": int(row.char_start),
            "char_end": int(row.char_end),
            "year": int(row.year),
            "category": row.category,
            "categories": row.categories.split(),
        }

        metadata_size = len(json.dumps(metadata, ensure_ascii=False).encode("utf-8"))

        if metadata_size > METADATA_MAX_BYTES:
            raise ValueError(f"Metadata limit exceeded: {row.chunk_id}")

        documents.append({
            "_id": row.chunk_id,
            "embedding": embedding.tolist(),
            **metadata,
        })

    return documents


def upload_chunks(index, strategy, df, embeddings, signature, force):
    statistics = read_json(UPLOAD_STATISTICS_FILE)
    cached = statistics.get(strategy, {})

    upload_signature = {
        **signature,
        "index": STRATEGIES[strategy],
        "data_sha256": file_hash(DATA_DIR / f"arxiv_chunks_{strategy}.parquet"),
        "embeddings_sha256": file_hash(EMBEDDINGS_DIR / f"chunks_{strategy}.npy"),
    }

    expected_ids = set(df["chunk_id"])
    existing_ids = get_document_ids(index)
    missing_ids = expected_ids - existing_ids
    obsolete_ids = existing_ids - expected_ids

    print(f"\nExisting documents: {len(existing_ids)}")
    print(f"Missing documents: {len(missing_ids)}")
    print(f"Obsolete documents: {len(obsolete_ids)}")

    if not force and cached.get("signature") == upload_signature and existing_ids == expected_ids:
        print("Index is up to date. Upload skipped.")
        return cached["statistics"]

    documents = prepare_documents(df, embeddings)

    if not force and cached.get("signature") == upload_signature:
        documents = [doc for doc in documents if doc["_id"] in missing_ids]

    statistics.pop(strategy, None)
    write_json(UPLOAD_STATISTICS_FILE, statistics)

    start = perf_counter()

    if documents:
        upsert_documents(index, documents)

    upload_seconds = perf_counter() - start

    if obsolete_ids:
        delete_documents(index, obsolete_ids)

    wait_for_documents(index, expected_ids)

    result = {
        "total_documents": len(expected_ids),
        "uploaded_documents": len(documents),
        "deleted_documents": len(obsolete_ids),
        "upload_seconds": round(upload_seconds, 4),
        "elapsed_seconds": round(perf_counter() - start, 4),
        "throughput": round(len(documents) / upload_seconds, 4) if documents else 0,
    }

    statistics[strategy] = {
        "signature": upload_signature,
        "statistics": result,
    }

    write_json(UPLOAD_STATISTICS_FILE, statistics)

    print("\n=== Upload results ===")
    for key, value in result.items():
        print(f"{key}: {value}")

    return result


def inspect_truncation(papers, model):
    print("\n=== Target information and truncation ===")
    results = []

    for query in QUERIES:
        if "evidence" not in query:
            continue

        paper = papers.loc[papers["arxiv_id"] == query["target"]].iloc[0]
        text = paper["title"] + " [SEP] " + paper["abstract"]
        position = text.lower().find(query["evidence"].lower())

        if position == -1:
            raise ValueError(f"Evidence not found: {query['evidence']}")

        encoded = model.tokenizer(
            text,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )

        evidence_end = position + len(query["evidence"])
        token_positions = [
            i for i, (start, end) in enumerate(encoded["offset_mapping"])
            if start < evidence_end and end > position
        ]

        truncated = model.tokenizer(
            text,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_offsets_mapping=True,
        )

        retained_end = max(end for start, end in truncated["offset_mapping"])

        result = {
            "query_type": query["type"],
            "arxiv_id": query["target"],
            "evidence": query["evidence"],
            "total_tokens": len(encoded["input_ids"]),
            "first_evidence_token": token_positions[0] + 1,
            "last_evidence_token": token_positions[-1] + 1,
            "evidence_fully_retained": evidence_end <= retained_end,
            "evidence_fully_truncated": position >= retained_end,
        }

        results.append(result)

        print()
        for key, value in result.items():
            print(f"{key}: {value}")

    return results


def baseline_search(papers, embeddings, query_vector):
    start = perf_counter()
    scores = embeddings @ query_vector
    order = np.argsort(-scores, kind="stable")
    elapsed_ms = (perf_counter() - start) * 1000

    results = []

    for rank, position in enumerate(order, start=1):
        paper = papers.iloc[position]

        results.append({
            "rank": rank,
            "arxiv_id": paper["arxiv_id"],
            "title": paper["title"],
            "category": paper["category"],
            "year": int(paper["year"]),
            "score": float(scores[position]),
        })

    return results, elapsed_ms


def chunk_search(index, chunks, query_vector):
    start = perf_counter()

    response = search_documents(
        index,
        query_vector,
        top_k=len(chunks),
        include_fields=[
            "arxiv_id", "title", "chunk", "chunk_index",
            "chunk_count", "word_count", "token_count",
            "year", "category",
        ],
    )

    elapsed_ms = (perf_counter() - start) * 1000

    if len(response.matches) != len(chunks):
        raise ValueError(
            f"Incomplete chunk ranking: {len(response.matches)} / {len(chunks)}"
        )

    chunk_results = []

    for rank, hit in enumerate(response.matches, start=1):
        chunk = chunks.loc[hit.id]

        chunk_results.append({
            "rank": rank,
            "chunk_id": hit.id,
            "arxiv_id": chunk["arxiv_id"],
            "title": chunk["title"],
            "category": chunk["category"],
            "year": int(chunk["year"]),
            "chunk_index": int(chunk["chunk_index"]),
            "chunk_count": int(chunk["chunk_count"]),
            "word_count": int(chunk["word_count"]),
            "token_count": int(chunk["token_count"]),
            "score": float(hit.score),
            "chunk": chunk["chunk"],
        })

    document_results = []
    seen = set()

    for chunk in chunk_results:
        arxiv_id = chunk["arxiv_id"]

        if arxiv_id in seen:
            continue

        seen.add(arxiv_id)

        document_results.append({
            **chunk,
            "chunk_rank": chunk["rank"],
            "rank": len(document_results) + 1,
        })

    if len(document_results) != DOCUMENT_COUNT:
        raise ValueError("Incomplete document ranking")

    return chunk_results, document_results, elapsed_ms


def evaluate_ranking(results, target):
    rank = next(
        (result["rank"] for result in results if result["arxiv_id"] == target),
        None,
    )

    return {
        "target_rank": rank,
        "hit_at_1": int(rank == 1),
        "hit_at_5": int(rank is not None and rank <= TOP_K),
        "reciprocal_rank": 1.0 / rank if rank else 0.0,
    }


def print_ranking(label, results, evaluation, elapsed_ms):
    print(f"\n=== {label} ===")
    print(f"Search time: {elapsed_ms:.3f} ms")
    print(f"Target rank: {evaluation['target_rank']}")
    print(f"Hit@1: {evaluation['hit_at_1']}")
    print(f"Hit@5: {evaluation['hit_at_5']}")

    for result in results[:TOP_K]:
        print(f"\n{result['rank']}. {result['title']}")
        print(f"   arXiv ID: {result['arxiv_id']}")
        print(f"   Category: {result['category']} | Year: {result['year']}")
        print(f"   Score: {result['score']:.8f}")

        if "chunk" in result:
            print(f"   Chunk: {result['chunk_index'] + 1}/{result['chunk_count']}")
            print(f"   Text: {result['chunk']}")


def document_overlap(first, second):
    first_ids = {result["arxiv_id"] for result in first[:TOP_K]}
    second_ids = {result["arxiv_id"] for result in second[:TOP_K]}
    return len(first_ids & second_ids)


def run_experiments(papers, baseline_embeddings, chunk_data, indexes, query_embeddings):
    experiments = []

    for query, vector in zip(QUERIES, query_embeddings):
        print(f"\n{'=' * 80}")
        print(f"Query: {query['text']}")
        print(f"Query type: {query['type']}")
        print(f"Target document: {query['target']}")

        baseline, elapsed_ms = baseline_search(papers, baseline_embeddings, vector)
        evaluation = evaluate_ranking(baseline, query["target"])

        print_ranking("BASELINE / documents", baseline, evaluation, elapsed_ms)

        result = {
            "query": query,
            "baseline": {
                "elapsed_ms": round(elapsed_ms, 3),
                "evaluation": evaluation,
                "documents": baseline,
            },
        }

        for strategy in STRATEGIES:
            chunks, documents, elapsed_ms = chunk_search(
                indexes[strategy], chunk_data[strategy], vector
            )

            evaluation = evaluate_ranking(documents, query["target"])
            chunk_evaluation = evaluate_ranking(chunks, query["target"])
            unique_documents = len({r["arxiv_id"] for r in chunks[:TOP_K]})

            print_ranking(f"{strategy.upper()} / chunks", chunks, chunk_evaluation, elapsed_ms)
            print_ranking(f"{strategy.upper()} / documents", documents, evaluation, elapsed_ms)

            print(f"\nUnique documents in TOP-{TOP_K} chunks: {unique_documents}")

            result[strategy] = {
                "elapsed_ms": round(elapsed_ms, 3),
                "evaluation": evaluation,
                "chunk_evaluation": chunk_evaluation,
                "unique_documents_in_top_5_chunks": unique_documents,
                "baseline_top_5_overlap": document_overlap(baseline, documents),
                "chunks": chunks[:TOP_K],
                "documents": documents,
            }

        result["fixed_semantic_top_5_overlap"] = document_overlap(
            result["fixed"]["documents"],
            result["semantic"]["documents"],
        )

        experiments.append(result)

    return experiments


def summarize_experiments(experiments):
    summary = {}

    for strategy in ("baseline", *STRATEGIES):
        evaluations = [experiment[strategy]["evaluation"] for experiment in experiments]
        ranks = [evaluation["target_rank"] for evaluation in evaluations]

        summary[strategy] = {
            "queries": len(experiments),
            "hit_at_1": round(float(np.mean([e["hit_at_1"] for e in evaluations])), 4),
            "hit_at_5": round(float(np.mean([e["hit_at_5"] for e in evaluations])), 4),
            "mrr": round(float(np.mean([e["reciprocal_rank"] for e in evaluations])), 4),
            "mean_target_rank": round(float(np.mean(ranks)), 4),
            "mean_search_ms": round(float(np.mean([
                experiment[strategy]["elapsed_ms"] for experiment in experiments
            ])), 4),
        }

        if strategy != "baseline":
            summary[strategy]["mean_unique_documents_in_top_5_chunks"] = round(
                float(np.mean([
                    experiment[strategy]["unique_documents_in_top_5_chunks"]
                    for experiment in experiments
                ])), 4
            )

    print("\n=== Target document ranking ===")

    ranking_table = pd.DataFrame([
        {
            "query": experiment["query"]["type"],
            "target": experiment["query"]["target"],
            "baseline": experiment["baseline"]["evaluation"]["target_rank"],
            "fixed": experiment["fixed"]["evaluation"]["target_rank"],
            "semantic": experiment["semantic"]["evaluation"]["target_rank"],
        }
        for experiment in experiments
    ])

    print(ranking_table.to_string(index=False))

    print("\n=== Search quality summary ===")
    print(pd.DataFrame(summary).T.to_string())

    return summary


def main():
    parser = argparse.ArgumentParser(description="Compare scientific abstract chunking strategies")
    parser.add_argument("--force", action="store_true", help="Rebuild and upload all chunks")
    parser.add_argument("--force-upload", action="store_true", help="Upload all cached chunks")
    args = parser.parse_args()

    papers, baseline_embeddings, source_hash = load_data()
    signature = get_cache_signature(source_hash)
    tokenizer = load_sentence_tokenizer()
    model = load_model()

    truncation_results = inspect_truncation(papers, model)

    chunk_data = {}
    chunk_embeddings = {}
    chunk_statistics = {}
    upload_statistics = {}

    for strategy in STRATEGIES:
        df, embeddings, statistics = build_or_load_chunks(
            papers, strategy, tokenizer, model, signature, args.force
        )

        chunk_data[strategy] = df
        chunk_embeddings[strategy] = embeddings
        chunk_statistics[strategy] = statistics

    print("\n=== Query embedding generation ===")

    start = perf_counter()

    query_embeddings = encode_texts(
        model, [query["text"] for query in QUERIES],
        normalize=True, show_progress=False,
    ).astype(np.float32, copy=False)

    query_embedding_ms = (perf_counter() - start) * 1000

    print(f"Queries: {len(QUERIES)}")
    print(f"Embedding generation time: {query_embedding_ms:.3f} ms")

    with connect() as pc:
        with (
            get_index(pc, FIXED_CHUNKS_INDEX, create=True) as fixed_index,
            get_index(pc, SEMANTIC_CHUNKS_INDEX, create=True) as semantic_index,
        ):
            indexes = {
                "fixed": fixed_index,
                "semantic": semantic_index,
            }

            for strategy, index in indexes.items():
                upload_statistics[strategy] = upload_chunks(
                    index, strategy, chunk_data[strategy],
                    chunk_embeddings[strategy], signature,
                    args.force or args.force_upload,
                )

            indexed_chunks = {
                strategy: df.set_index("chunk_id", drop=False)
                for strategy, df in chunk_data.items()
            }

            experiments = run_experiments(
                papers, baseline_embeddings, indexed_chunks,
                indexes, query_embeddings,
            )

    summary = summarize_experiments(experiments)

    output = {
        "configuration": signature,
        "query_embedding_generation_ms": round(query_embedding_ms, 3),
        "truncation_analysis": truncation_results,
        "chunk_statistics": chunk_statistics,
        "upload_statistics": upload_statistics,
        "experiments": experiments,
        "summary": summary,
    }

    write_json(OUTPUT_FILE, output)
    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
