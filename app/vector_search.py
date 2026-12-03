
import numpy as np


def euclidean_search(vectors, query_vector, k=5):
    vectors = np.asarray(vectors, dtype=np.float32)
    query_vector = np.asarray(query_vector, dtype=np.float32)
    if vectors.ndim != 2 or query_vector.shape != (vectors.shape[1],):
        raise ValueError("Expected an (n, d) matrix and a (d,) query")
    if not 0 < k <= len(vectors):
        raise ValueError("k must be between 1 and the number of vectors")

    # Distance from query to every stored vector
    distances = np.linalg.norm(
        vectors - query_vector,
        axis=1
    )

    # Lowest distance is best
    indices = np.argsort(distances)[:k]

    return [
        (int(index), float(distances[index]))
        for index in indices
    ]


def cosine_search(vectors, query_vector, k=5):
    vectors = np.asarray(vectors, dtype=np.float32)
    query_vector = np.asarray(query_vector, dtype=np.float32)
    if vectors.ndim != 2 or query_vector.shape != (vectors.shape[1],):
        raise ValueError("Expected an (n, d) matrix and a (d,) query")
    if not 0 < k <= len(vectors):
        raise ValueError("k must be between 1 and the number of vectors")

    dot_products = vectors @ query_vector

    vector_norms = np.linalg.norm(
        vectors,
        axis=1
    )

    query_norm = np.linalg.norm(query_vector)

    if query_norm == 0 or np.any(vector_norms == 0):
        raise ValueError("Zero vector detected")

    similarities = dot_products / (
        vector_norms * query_norm
    )

    # Highest similarity is best
    indices = np.argsort(-similarities)[:k]

    return [
        (int(index), float(similarities[index]))
        for index in indices
    ]
