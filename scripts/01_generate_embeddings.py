"""Generate Gemini vectors when source text and a key are available."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import (
    DATASET_SIZE, EURI_API_KEY, GEMINI_API_KEY, EMBEDDING_PROVIDER,
    EMBEDDING_MODEL, GEMINI_MODEL,
)
from app.dataset import DATA_DIR, DATA_FILE, QUERY_FILE, SOURCE_NAME


def main():
    source_file = DATA_DIR / "documents.json"
    docs = json.loads(source_file.read_text(encoding="utf-8")) if source_file.exists() and source_file.stat().st_size else []
    if EMBEDDING_PROVIDER == "gemini" and not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing from .env")
    if EMBEDDING_PROVIDER == "euri" and not EURI_API_KEY:
        raise ValueError("EURI_API_KEY is missing from .env")
    if not docs:
        raise ValueError("data/documents.json is empty; add source texts before embedding.")

    query_file = DATA_DIR / "query.txt"
    query_text = query_file.read_text(encoding="utf-8").strip() if query_file.exists() else "Find the passage that answers the most relevant question."
    active_model = GEMINI_MODEL if EMBEDDING_PROVIDER == "gemini" else EMBEDDING_MODEL
    expected_source = f"{SOURCE_NAME} with {active_model} via {EMBEDDING_PROVIDER}"
    if DATA_FILE.exists() and QUERY_FILE.exists():
        saved = np.load(DATA_FILE, allow_pickle=False)
        if (
            "source" in saved
            and str(saved["source"]) == expected_source
            and np.array_equal(saved["documents"], np.asarray(docs))
            and ("query_text" not in saved or str(saved["query_text"]) == query_text)
        ):
            print(f"Matching {len(docs)} embeddings and query already exist; skipping API calls.")
            return

    from app.embedding_service import generate_embeddings, generate_query_embedding
    docs = docs[:DATASET_SIZE]
    checkpoint = DATA_DIR / "gemini_embeddings_progress.npy"
    vectors = generate_embeddings(docs, checkpoint_path=checkpoint)
    ids = np.asarray([f"doc_{i}" for i in range(len(docs))])
    query = generate_query_embedding(query_text)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_FILE, vectors=vectors, documents=np.asarray(docs),
                        vector_ids=ids, source=np.asarray(f"{SOURCE_NAME} with {active_model} via {EMBEDDING_PROVIDER}"),
                        query_text=np.asarray(query_text))
    np.save(QUERY_FILE, query)
    if isinstance(vectors, np.memmap):
        vectors.flush()
        vectors._mmap.close()
    checkpoint.unlink(missing_ok=True)
    checkpoint.with_suffix(".json").unlink(missing_ok=True)
    print(f"Generated {len(docs)} {active_model} vectors via {EMBEDDING_PROVIDER} with shape {vectors.shape}.")


if __name__ == "__main__":
    main()
