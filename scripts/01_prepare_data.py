
import json
import os
import random
import heapq
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"

DATASET = "Cornell-University/arxiv/versions/318"
SOURCE_FILENAME = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = DATA_DIR / "arxiv_subset.parquet"

RANDOM_SEED = 42
LONGEST_ABSTRACTS = 30

CATEGORY_QUOTAS = {
    "cs.LG": 2000,
    "cs.CV": 2000,
    "cs.CL": 1500,
    "cs.AI": 1500,
    "cs.NE": 500,
    "stat.ML": 500,
    "other": 2000,
}

PERIOD_QUOTAS = {
    "before_2015": 20,
    "2015_2021": 30,
    "2022_2026": 50,
}


def download_dataset():
    input_file = CACHE_DIR / "datasets" / DATASET / SOURCE_FILENAME

    if not input_file.is_file():
        os.environ["KAGGLEHUB_CACHE"] = str(CACHE_DIR)

        import kagglehub

        dataset_dir = Path(kagglehub.dataset_download(DATASET))
        input_file = dataset_dir / SOURCE_FILENAME

    if not input_file.is_file():
        raise FileNotFoundError(input_file)

    print(f"Dataset location: {input_file}")
    return input_file


def extract_year(paper):
    try:
        year = int(paper["versions"][0]["created"].split()[3])
        return year if 1900 <= year <= 2026 else None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def get_period(year):
    if year < 2015:
        return "before_2015"
    if year < 2022:
        return "2015_2021"
    return "2022_2026"


def get_stratum(category, year):
    category_group = category if category in CATEGORY_QUOTAS else "other"
    return category_group, get_period(year)


def prepare_paper(paper):
    paper_id = paper.get("id")
    title = " ".join((paper.get("title") or "").split())
    abstract = " ".join((paper.get("abstract") or "").split())
    authors = " ".join((paper.get("authors") or "").split())
    categories = (paper.get("categories") or "").split()
    year = extract_year(paper)

    if not all((paper_id, title, abstract, authors, categories, year)):
        return None

    return {
        "arxiv_id": paper_id,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "year": year,
        "category": categories[0],
        "categories": " ".join(categories),
    }


def build_sample(input_file):
    rng = random.Random(RANDOM_SEED)

    quotas = {
        (category, period): count * percentage // 100
        for category, count in CATEGORY_QUOTAS.items()
        for period, percentage in PERIOD_QUOTAS.items()
    }

    reservoirs = defaultdict(list)
    counters = Counter()
    longest = []
    valid_records = 0

    with input_file.open("rb") as f, tqdm(
        total=input_file.stat().st_size, desc="Sampling dataset",
        unit="B", unit_scale=True, unit_divisor=1024
    ) as progress:

        for line in f:
            progress.update(len(line))

            try:
                paper = prepare_paper(json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError, AttributeError, TypeError):
                continue

            if paper is None:
                continue

            valid_records += 1
            stratum = get_stratum(paper["category"], paper["year"])
            quota = quotas[stratum]

            counters[stratum] += 1
            reservoir = reservoirs[stratum]

            # Reservoir sampling within each stratum.
            if len(reservoir) < quota:
                reservoir.append(paper)
            else:
                position = rng.randrange(counters[stratum])
                if position < quota:
                    reservoir[position] = paper

            # Keep the longest abstracts using a bounded min-heap.
            word_count = len(paper["abstract"].split())
            item = (word_count, valid_records, paper)

            if len(longest) < LONGEST_ABSTRACTS:
                heapq.heappush(longest, item)
            elif item[:2] > longest[0][:2]:
                heapq.heapreplace(longest, item)

    print(f"\nValid source records: {valid_records:,}")

    # Include the longest abstracts without exceeding stratum quotas.
    mandatory = defaultdict(dict)

    for _, _, paper in longest:
        stratum = get_stratum(paper["category"], paper["year"])
        mandatory[stratum][paper["arxiv_id"]] = paper

    selected = []

    for stratum, quota in quotas.items():
        reservoir = reservoirs[stratum]
        required = mandatory[stratum]

        if len(reservoir) < quota:
            raise ValueError(f"Insufficient records for stratum {stratum}: {len(reservoir)} / {quota}")

        if len(required) > quota:
            raise ValueError(f"Mandatory records exceed quota for stratum {stratum}")

        candidates = [paper for paper in reservoir if paper["arxiv_id"] not in required]
        remaining = quota - len(required)

        selected.extend(required.values())
        selected.extend(rng.sample(candidates, remaining))

    rng.shuffle(selected)

    df = pd.DataFrame(selected)
    expected_count = sum(CATEGORY_QUOTAS.values())

    if len(df) != expected_count:
        raise ValueError(f"Unexpected sample size: {len(df)} / {expected_count}")

    if not df["arxiv_id"].is_unique:
        raise ValueError("Duplicate arXiv IDs detected")

    return df


def print_statistics(df):
    print("\n=== Sample overview ===")
    print(f"Total records: {len(df):,}")
    print(f"Unique IDs: {df['arxiv_id'].nunique():,}")
    print(f"Publication years: {df['year'].min()} - {df['year'].max()}")

    category_groups = df["category"].where(df["category"].isin(CATEGORY_QUOTAS), "other")
    periods = df["year"].map(get_period)

    print("\n=== Distribution by category and period ===")

    distribution = pd.crosstab(category_groups, periods, margins=True)
    distribution = distribution.reindex(
        index=[*CATEGORY_QUOTAS, "All"],
        columns=[*PERIOD_QUOTAS, "All"],
        fill_value=0,
    )

    print(distribution.to_string())

    print("\n=== Primary categories (TOP 20) ===")
    print(df["category"].value_counts().head(20).to_string())

    print("\n=== Distribution by year ===")
    print(df["year"].value_counts().sort_index().to_string())

    lengths = df["abstract"].str.split().str.len()

    print("\n=== Abstract length statistics (words) ===")
    print(lengths.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(2).to_string())

    print("\n=== Abstract length thresholds ===")

    for threshold in (100, 200, 300, 400, 500, 1000):
        print(f">= {threshold:4d} words: {(lengths >= threshold).sum():,}")

    print("\n=== Sample record ===")
    print(df.iloc[0].to_string())


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Prepare a stratified arXiv subset")
    parser.add_argument("--force", action="store_true", help="Rebuild the existing subset")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.is_file() and not args.force:
        print(f"Using existing subset: {OUTPUT_FILE}")
        df = pd.read_parquet(OUTPUT_FILE)
    else:
        input_file = download_dataset()
        df = build_sample(input_file)
        df.to_parquet(OUTPUT_FILE, index=False)

        print(f"\nSubset saved to: {OUTPUT_FILE}")
        print(f"File size: {OUTPUT_FILE.stat().st_size / 1024**2:.2f} MiB")

    print_statistics(df)


if __name__ == "__main__":
    main()
