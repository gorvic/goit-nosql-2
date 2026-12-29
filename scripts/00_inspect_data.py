
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = ROOT_DIR / "cache"

DATASET = "Cornell-University/arxiv/versions/318"
SOURCE_FILENAME = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = DATA_DIR / "arxiv_statistics.json"

TARGET_CATEGORIES = ("cs.AI", "cs.LG", "cs.CV", "cs.CL", "cs.NE", "stat.ML")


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
    print(f"Dataset size: {input_file.stat().st_size / 1024**3:.2f} GiB")

    return input_file


def extract_year(paper):
    try:
        created = paper["versions"][0]["created"]
        return datetime.strptime(created, "%a, %d %b %Y %H:%M:%S %Z").year
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def length_statistics(histogram):
    total = sum(histogram.values())

    if not total:
        return {}

    distribution = sorted(histogram.items())

    def percentile(q):
        position = max(1, q * total)
        cumulative = 0

        for value, count in distribution:
            cumulative += count
            if cumulative >= position:
                return value

    return {
        "min": min(histogram),
        "max": max(histogram),
        "mean": round(sum(length * count for length, count in distribution) / total, 2),
        "median": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
    }


def inspect_dataset(input_file):
    counters = Counter()
    years = Counter()
    categories = Counter()
    all_categories = Counter()
    category_years = defaultdict(Counter)
    abstract_lengths = Counter()

    with input_file.open("rb") as f, tqdm(
        total=input_file.stat().st_size, desc="Inspecting dataset",
        unit="B", unit_scale=True, unit_divisor=1024
    ) as progress:

        for line in f:
            progress.update(len(line))
            counters["total_lines"] += 1

            if not line.strip():
                counters["empty_lines"] += 1
                continue

            try:
                paper = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                counters["invalid_json"] += 1
                continue

            if not isinstance(paper, dict):
                counters["invalid_record"] += 1
                continue

            counters["total_records"] += 1

            paper_id = paper.get("id")
            title = paper.get("title") or ""
            abstract = paper.get("abstract") or ""
            authors = paper.get("authors") or ""
            category_list = (paper.get("categories") or "").split()
            year = extract_year(paper)

            issues = {
                "missing_id": not paper_id,
                "missing_title": not title.strip(),
                "missing_abstract": not abstract.strip(),
                "missing_authors": not authors.strip(),
                "missing_category": not category_list,
                "invalid_year": year is None,
            }

            for name, condition in issues.items():
                if condition:
                    counters[name] += 1

            if any(issues.values()):
                counters["incomplete_records"] += 1
                continue

            counters["valid_records"] += 1

            primary_category = category_list[0]
            word_count = len(abstract.split())

            years[year] += 1
            categories[primary_category] += 1
            all_categories.update(set(category_list))
            category_years[primary_category][year] += 1
            abstract_lengths[word_count] += 1

    return {
        "dataset": DATASET,
        "source_file": input_file.name,
        "source_size_bytes": input_file.stat().st_size,
        "records": dict(counters),
        "years": dict(sorted(years.items())),
        "primary_categories": dict(categories.most_common()),
        "all_categories": dict(all_categories.most_common()),
        "category_years": {
            category: dict(sorted(distribution.items()))
            for category, distribution in sorted(category_years.items())
        },
        "abstract_length_words": length_statistics(abstract_lengths),
        "abstract_length_distribution": dict(sorted(abstract_lengths.items())),
        "abstract_length_thresholds": {
            str(threshold): sum(count for length, count in abstract_lengths.items() if length >= threshold)
            for threshold in (100, 200, 300, 400, 500, 1000)
        },
    }


def print_statistics(stats):
    print("\n=== Dataset overview ===")

    for name, value in stats["records"].items():
        print(f"{name:30s} {value:>12,}")

    print("\n=== Distribution by year ===")

    for year, count in stats["years"].items():
        print(f"{year}: {count:>12,}")

    print("\n=== Primary categories (TOP 30) ===")

    for category, count in list(stats["primary_categories"].items())[:30]:
        print(f"{category:15s} {count:>12,}")

    print("\n=== Target categories ===")
    print(f"{'Category':12s} {'Primary':>12s} {'All':>12s} {'< 2015':>12s} {'Last 5y':>12s}")

    current_year = datetime.now().year
    recent_year = current_year - 4

    for category in TARGET_CATEGORIES:
        distribution = stats["category_years"].get(category, {})

        older = sum(count for year, count in distribution.items() if year < 2015)
        recent = sum(count for year, count in distribution.items() if recent_year <= year <= current_year)

        primary = stats["primary_categories"].get(category, 0)
        total = stats["all_categories"].get(category, 0)

        print(f"{category:12s} {primary:12,} {total:12,} {older:12,} {recent:12,}")

    print("\n=== Abstract length statistics (words) ===")

    for name, value in stats["abstract_length_words"].items():
        print(f"{name:15s} {value:>12,}")

    print("\n=== Abstract length thresholds ===")

    for threshold, count in stats["abstract_length_thresholds"].items():
        print(f">= {threshold:>4s} words: {count:>12,}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    input_file = download_dataset()
    stats = inspect_dataset(input_file)
    print_statistics(stats)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\nStatistics saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
