
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from app.dataset import load_dataset

vectors, _, _, query_vector, source = load_dataset()
vectors = vectors.astype(np.float64)
query_vector = query_vector.astype(np.float64)
print("Data source:", source)

# Original cosine similarity
original_cosine = (
    vectors @ query_vector
) / (
    np.linalg.norm(vectors, axis=1)
    * np.linalg.norm(query_vector)
)

# Normalize every stored vector
normalized_vectors = vectors / np.linalg.norm(
    vectors,
    axis=1,
    keepdims=True
)

# Normalize query
normalized_query = query_vector / np.linalg.norm(
    query_vector
)

# Dot product on normalized vectors
normalized_dot = normalized_vectors @ normalized_query

# Compare
print(
    "Scores equal:",
    np.allclose(
        original_cosine,
        normalized_dot,
        atol=1e-5
    )
)

cosine_ranking = np.argsort(-original_cosine, kind="stable")[:5]
dot_ranking = np.argsort(-normalized_dot, kind="stable")[:5]

print(
    "Top-5 rankings equal:",
    np.array_equal(
        cosine_ranking,
        dot_ranking
    )
)
