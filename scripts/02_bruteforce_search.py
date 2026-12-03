import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.dataset import load_dataset

from app.vector_search import (
    euclidean_search,
    cosine_search
)

from app.config import TOP_K

vectors, documents, vector_ids, query_vector, source = load_dataset()
print("Data source:", source)

print("Vector matrix:", vectors.shape)
print("Query vector:", query_vector.shape)

euclidean_results = euclidean_search(
    vectors,
    query_vector,
    TOP_K
)

cosine_results = cosine_search(
    vectors,
    query_vector,
    TOP_K
)

print("\nEUCLIDEAN TOP K")

for index, distance in euclidean_results:
    print(
        vector_ids[index],
        "Distance:",
        round(distance, 6)
    )
    print(documents[index])


print("\nCOSINE TOP K")

for index, similarity in cosine_results:
    print(
        vector_ids[index],
        "Similarity:",
        round(similarity, 6)
    )
    print(documents[index])
