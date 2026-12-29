
import os

from pathlib import Path
from time import monotonic, sleep

from dotenv import load_dotenv
from pinecone import Pinecone, DenseVectorQuery
from pinecone.errors.exceptions import PayloadTooLargeError
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]

PAPERS_INDEX = "arxiv-papers"
FIXED_CHUNKS_INDEX = "arxiv-chunks-fixed"
SEMANTIC_CHUNKS_INDEX = "arxiv-chunks-semantic"

VECTOR_FIELD = "embedding"
DIMENSION = 768
METRIC = "cosine"

CLOUD = "aws"
REGION = "us-east-1"
NAMESPACE = "__default__"

BATCH_SIZE = 100
WAIT_TIMEOUT = 300
POLL_INTERVAL = 5


def connect():
    load_dotenv(ROOT_DIR / ".env")

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY is not configured")

    return Pinecone(api_key=api_key)


def get_index(pc, name, create=False):
    if not pc.indexes.exists(name):
        if not create:
            raise ValueError(f"Index does not exist: {name}")

        print(f"Creating index: {name}")

        pc.indexes.create(
            name=name,
            schema={"fields": {
                VECTOR_FIELD: {
                    "type": "dense_vector",
                    "dimension": DIMENSION,
                    "metric": METRIC,
                }
            }},
            deployment={
                "deployment_type": "managed",
                "cloud": CLOUD,
                "region": REGION,
            },
            timeout=WAIT_TIMEOUT,
        )

    deadline = monotonic() + WAIT_TIMEOUT

    while True:
        info = pc.indexes.describe(name)

        if info.status.ready:
            break

        if monotonic() >= deadline:
            raise TimeoutError(f"Index is not ready: {name}")

        sleep(POLL_INTERVAL)

    field = info.schema.fields.get(VECTOR_FIELD)

    if field is None:
        raise ValueError(f"Vector field is missing: {VECTOR_FIELD}")

    if field.dimension != DIMENSION or field.metric != METRIC:
        raise ValueError(f"Incompatible index configuration: {name}")

    if info.deployment.cloud != CLOUD or info.deployment.region != REGION:
        raise ValueError(f"Incompatible index deployment: {name}")

    print(f"Index: {name}")
    print(f"Dimension: {field.dimension}")
    print(f"Metric: {field.metric}")
    print(f"Cloud: {info.deployment.cloud}")
    print(f"Region: {info.deployment.region}")
    print(f"Namespace: {NAMESPACE}")
    print("Status: Ready")

    return pc.index(host=info.host)


def get_vector_count(index):
    stats = index.describe_index_stats()
    namespace = stats.namespaces.get(NAMESPACE)

    return namespace.vector_count if namespace else 0


def get_document_ids(index):
    return {
        document.id
        for document in index.documents.list(namespace=NAMESPACE)
    }


def upsert_documents(index, documents, batch_size=BATCH_SIZE):
    position = 0

    with tqdm(total=len(documents), desc="Upserting documents", unit="doc") as progress:
        while position < len(documents):
            batch = documents[position:position + batch_size]

            try:
                index.documents.upsert(namespace=NAMESPACE, documents=batch)
            except PayloadTooLargeError:
                if batch_size == 1:
                    raise

                batch_size = max(1, batch_size // 2)
                tqdm.write(f"Request payload too large. Reducing batch size to {batch_size}.")
                continue

            position += len(batch)
            progress.update(len(batch))


def delete_documents(index, ids, batch_size=BATCH_SIZE):
    ids = sorted(ids)

    for start in tqdm(range(0, len(ids), batch_size), desc="Deleting obsolete documents"):
        index.documents.delete(
            namespace=NAMESPACE,
            ids=ids[start:start + batch_size]
        )


def wait_for_documents(index, expected_ids):
    deadline = monotonic() + WAIT_TIMEOUT
    expected_count = len(expected_ids)

    print("\nWaiting for index synchronization...")

    while True:
        count = get_vector_count(index)

        if count == expected_count:
            actual_ids = get_document_ids(index)

            if actual_ids == expected_ids:
                print(f"Indexed documents: {count:,}")
                return

        if monotonic() >= deadline:
            raise TimeoutError(
                f"Index synchronization timed out: {count:,} / {expected_count:,}"
            )

        sleep(POLL_INTERVAL)


def search_documents(index, vector, top_k=5, metadata_filter=None, include_fields=None):
    return index.documents.search(
        namespace=NAMESPACE,
        top_k=top_k,
        score_by=[DenseVectorQuery(field=VECTOR_FIELD, values=vector.tolist())],
        filter=metadata_filter,
        include_fields=include_fields or [
            "arxiv_id", "title", "abstract", "authors", "year", "category", "categories"
        ],
    )
