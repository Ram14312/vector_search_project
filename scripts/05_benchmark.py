
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import statistics
from qdrant_client import models
from app.dataset import load_dataset
from app.config import QDRANT_URL

from app.qdrant_service import (
    client,
    create_collection,
    insert_vectors,
    search_vectors
)

from app.vector_search import cosine_search

vectors, documents, vector_ids, query_vector, source = load_dataset()
print("Data source:", source)


def measure_numpy(data, query, runs=30):

    # Warm-up
    cosine_search(data, query, k=5)

    times = []

    for _ in range(runs):

        start = time.perf_counter()

        cosine_search(data, query, k=5)

        times.append(time.perf_counter() - start)

    return statistics.median(times) * 1000


def measure_qdrant(
    collection_name,
    query,
    exact,
    runs=30
):

    # Warm-up
    search_vectors(
        collection_name,
        query,
        k=5,
        exact=exact
    )

    times = []

    for _ in range(runs):

        start = time.perf_counter()

        search_vectors(
            collection_name,
            query,
            k=5,
            exact=exact
        )

        times.append(time.perf_counter() - start)

    return statistics.median(times) * 1000


def calculate_recall(data, query, collection_name, k=5):

    exact_results = cosine_search(
        data,
        query,
        k=k
    )

    exact_ids = {
        index for index, score in exact_results
    }

    approximate_results = search_vectors(
        collection_name,
        query,
        k=k,
        exact=False,
        hnsw_ef=128
    )

    approximate_ids = {
        point.id for point in approximate_results
    }

    return len(exact_ids.intersection(approximate_ids)) / k


for n in [1000, 10000]:

    if len(vectors) < n:
        print(
            f"Skipping {n}: only {len(vectors)} "
            "vectors are available."
        )
        continue

    current_vectors = vectors[:n]
    current_documents = documents[:n]
    current_ids = vector_ids[:n]

    collection_name = f"benchmark_{n}"

    print(f"\nBenchmark: {n} vectors")

    # Prepare Qdrant collection
    create_collection(
        collection_name,
        current_vectors.shape[1],
        models.Distance.COSINE,
        use_hnsw=bool(QDRANT_URL)
    )

    insert_vectors(
        collection_name,
        current_vectors,
        current_documents,
        current_ids
    )

    if QDRANT_URL:
        # Ensure the server builds an HNSW index even for this small demo.
        client.update_collection(
            collection_name=collection_name,
            optimizer_config=models.OptimizersConfigDiff(indexing_threshold=1)
        )
        for attempt in range(300):
            info = client.get_collection(collection_name)
            if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= n:
                break
            if attempt % 30 == 0:
                print(f"Waiting for HNSW indexing: {info.indexed_vectors_count or 0}/{n}", flush=True)
            time.sleep(1)
        else:
            raise RuntimeError(f"HNSW indexing not ready for {collection_name}")

    numpy_ms = measure_numpy(
        current_vectors,
        query_vector
    )

    qdrant_exact_ms = measure_qdrant(
        collection_name,
        query_vector,
        exact=True
    )

    if QDRANT_URL:
        qdrant_hnsw_ms = measure_qdrant(collection_name, query_vector, exact=False)
        recall = calculate_recall(current_vectors, query_vector, collection_name)

    print(f"NumPy brute force: {numpy_ms:.3f} ms")
    print(f"Qdrant exact:      {qdrant_exact_ms:.3f} ms")
    if QDRANT_URL:
        print(f"Qdrant HNSW:       {qdrant_hnsw_ms:.3f} ms")
        print(f"Recall@5:          {recall:.2f}")
    else:
        print("Qdrant HNSW:       skipped (configure QDRANT_URL)")
        print("Recall@5:          skipped (configure QDRANT_URL)")
