# Vector search: NumPy and Qdrant

This project works through vector similarity by hand, implements exact top-k retrieval in NumPy, checks the rankings against Qdrant, and benchmarks the search paths.

## Requirements and data

Use Python 3.10 or later. Install dependencies with `pip install -r requirements.txt`.

The project uses 10,000 short passages (at most 160 characters each) from *The Keepers of Lantern Bay*, an original story written for this project. The story follows a small seaside town through twelve chapters: a great storm, a night market, a glasshouse garden, an observatory, a reef rescue, a kite festival, a solar ferry, a lost map, harbor music, a map library, an orchard, and a frozen winter. Characters are referred to by name only, with no pronouns, religion, caste, nationality or gender roles, so the text is neutral for any audience. The prepared passages are in `data/documents.json` and the query is in `data/query.txt`.

Run `python scripts/00_prepare_story.py` to rebuild the corpus. It is deterministic: every run produces the same 10,000 passages. The query asks *"Who repaired the broken tide clock in the north lighthouse during the great storm?"*, and exactly one passage answers it. The earlier SQuAD-based files are kept in `archive_squad/`. Script 01 can use either Gemini directly or Gemini through Euron's OpenAI-compatible EURI embeddings endpoint. For EURI, set `EURI_API_KEY`, `EURI_BASE_URL`, and `EMBEDDING_MODEL`. For direct Google access, set `GEMINI_API_KEY` and `EMBEDDING_PROVIDER=gemini` (optional `GEMINI_MODEL`, default `gemini-embedding-2`). If `EMBEDDING_PROVIDER` is omitted, the script chooses direct Gemini when `GEMINI_API_KEY` is present, otherwise EURI. The project no longer substitutes random vectors.



Qdrant scripts use an in-memory local Qdrant by default. To run against a Qdrant server, set `QDRANT_URL` (and `QDRANT_API_KEY` if needed) in `.env`. In-memory Qdrant supports the exact comparison and timing, but it does not build an HNSW index; HNSW timing therefore requires a server.

## Run the exercises

From the project root:

```powershell
python scripts/00_prepare_story.py
python scripts/00_math_example.py
python scripts/01_generate_embeddings.py
python scripts/02_bruteforce_search.py
python scripts/03_qdrant_comparison.py
python scripts/04_normalization.py
python scripts/05_benchmark.py
```

Search and benchmark scripts load the same saved EURI/Gemini vectors and query. Embedding progress is checkpointed so a later run resumes completed batches. Set `QDRANT_URL` and (if required) `QDRANT_API_KEY` in `.env` to run against a server and measure HNSW.

## 1. Hand calculation

For query **q = (2, 4)**:

| Point | Euclidean distance | Cosine similarity |
|---|---:|---:|
| (2, 3) | `sqrt((2−2)² + (3−4)²) = 1` | `16 / (sqrt(13) sqrt(20)) ≈ 0.9923` |
| (1, 2) | `sqrt((1−2)² + (2−4)²) = sqrt(5) ≈ 2.2361` | `10 / (sqrt(5) sqrt(20)) = 1` |
| (0, 4) | `sqrt((0−2)² + (4−4)²) = 2` | `16 / (4 sqrt(20)) ≈ 0.8944` |

Euclidean ranking (nearest first): **(2, 3), (0, 4), (1, 2)**.

Cosine ranking (most similar first): **(1, 2), (2, 3), (0, 4)**.

## 2–3. Exact top-k and Qdrant comparison

`app/vector_search.py` computes Euclidean distance to all rows and sorts ascending; cosine similarity divides each dot product by the two vector norms and sorts descending. `scripts/03_qdrant_comparison.py` inserts the same rows into separate Euclidean and cosine collections, asks Qdrant for exact results, prints both ID rankings, and raises an error if either ranking differs from NumPy.

The query asks who repaired the broken tide clock during the great storm. In the 10,000-vector run, NumPy ranks the answer passage `doc_2994` (Wren the clockmaker repairing the tide clock) first, followed by four passages about winding the same tide clock: `doc_2994, doc_5089, doc_4442, doc_7126, doc_5292` for both Euclidean distance and cosine similarity. Script 03 checks that Qdrant returns the same order and prints both rankings.

Point IDs are stored in Qdrant as integer offsets, while the original IDs are retained in payloads. This lets the script compare the same order and display stable labels.

## 4. Normalization and dot product

For nonzero vectors, normalize each vector as **v̂ = v / ||v||**. Then:

`cosine(q, v) = (q · v) / (||q|| ||v||) = q̂ · v̂`.

So cosine similarity and the dot product have identical scores and rankings when both inputs are normalized. The normalization script checks score closeness and ranking equality on the dataset. For unit vectors, squared Euclidean distance is also `2 − 2(q̂ · v̂)`, so Euclidean distance and cosine induce the same ranking too.

## 5. Timing and HNSW

The benchmark compares median query latency over 30 runs for NumPy exact search and Qdrant exact search on the first 1,000 and 10,000 vectors. With a configured Qdrant server, it also measures Qdrant HNSW and computes Recall@5 against the NumPy exact top five. It warms each search path before timing; collection creation and insertion are outside the query timings.

Run this benchmark after generating the real Gemini vectors. It reports median query latency over 30 runs; collection creation, insertion, and index building are excluded. Remote request/network latency is included in Qdrant times.

| Vectors | NumPy exact (ms) | Qdrant exact (ms) | Qdrant HNSW (ms) | Recall@5 |
|---:|---:|---:|---:|---:|
| 1,000 | 5.755 | 233.363 | 234.305 | 1.00 |
| 10,000 | 55.475 | 241.351 | 235.060 | 1.00 |

These are medians from the configured remote Qdrant run on this workspace (30 searches per method; setup, upload, and indexing excluded). Qdrant network latency dominates these timings. Recall@5 is 1.00 for this one query; it is not a broad recall evaluation. Timings depend on hardware, network, and Qdrant configuration.

Brute force computes a distance or similarity against every stored vector for each query. HNSW builds a multi-layer graph during indexing and searches by navigating promising neighboring vectors. It reduces the number of vectors examined for many workloads, trading exactness for speed and using extra index memory and build time. Recall@5 measures how many of the approximate top five are also in the exact top five. HNSW does not make the mathematical comparison cheaper; it avoids comparing with every vector.
