"""Hand-worked 2D example: distances and cosine similarities."""

import numpy as np

points = np.asarray([[2, 3], [1, 2], [0, 4]], dtype=float)
query = np.asarray([2, 4], dtype=float)
names = ["(2, 3)", "(1, 2)", "(0, 4)"]

distances = np.linalg.norm(points - query, axis=1)
cosines = points @ query / (np.linalg.norm(points, axis=1) * np.linalg.norm(query))

print("Query:", tuple(map(int, query)))
print("Euclidean (smaller is better):")
for i in np.argsort(distances):
    print(f"  {names[i]}: {distances[i]:.6f}")
print("Cosine (larger is better):")
for i in np.argsort(-cosines):
    print(f"  {names[i]}: {cosines[i]:.6f}")
