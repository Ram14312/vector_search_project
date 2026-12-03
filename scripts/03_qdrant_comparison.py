import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import models
from app.dataset import load_dataset

from app.config import TOP_K
from app.qdrant_service import (
    client,
    create_collection,
    insert_vectors,
    search_vectors
)

from app.vector_search import (
    euclidean_search,
    cosine_search
)

vectors, documents, vector_ids, query_vector, source = load_dataset()
print("Data source:", source)

dimension = vectors.shape[1]

# Create Euclidean collection
create_collection(
    "gemini_euclidean",
    dimension,
    models.Distance.EUCLID,
    use_hnsw=False
)

# Create cosine collection
create_collection(
    "gemini_cosine",
    dimension,
    models.Distance.COSINE,
    use_hnsw=False
)

# Insert identical vectors into both
for name in ["gemini_euclidean", "gemini_cosine"]:

    insert_vectors(
        name,
        vectors,
        documents,
        vector_ids
    )


# NumPy results
numpy_euclidean = euclidean_search(
    vectors,
    query_vector,
    TOP_K
)

numpy_cosine = cosine_search(
    vectors,
    query_vector,
    TOP_K
)

# Qdrant exact results
qdrant_euclidean = search_vectors(
    "gemini_euclidean",
    query_vector,
    TOP_K,
    exact=True
)

qdrant_cosine = search_vectors(
    "gemini_cosine",
    query_vector,
    TOP_K,
    exact=True
)

# Extract IDs
numpy_euclidean_ids = [
    str(vector_ids[index])
    for index, score in numpy_euclidean
]

numpy_cosine_ids = [
    str(vector_ids[index])
    for index, score in numpy_cosine
]

qdrant_euclidean_ids = [
    point.payload["vector_id"]
    for point in qdrant_euclidean
]

qdrant_cosine_ids = [
    point.payload["vector_id"]
    for point in qdrant_cosine
]

print("\nNUMPY VS QDRANT")

print(
    "Euclidean match:",
    numpy_euclidean_ids == qdrant_euclidean_ids
)

print(
    "Cosine match:",
    numpy_cosine_ids == qdrant_cosine_ids
)
print("NumPy Euclidean IDs:", numpy_euclidean_ids)
print("Qdrant Euclidean IDs:", qdrant_euclidean_ids)
print("NumPy cosine IDs:", numpy_cosine_ids)
print("Qdrant cosine IDs:", qdrant_cosine_ids)

if numpy_euclidean_ids != qdrant_euclidean_ids or numpy_cosine_ids != qdrant_cosine_ids:
    raise AssertionError("Qdrant exact rankings differ from NumPy")
