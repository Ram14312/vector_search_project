"""Generate Gemini embeddings through EURI or the direct Gemini API."""

import hashlib
import json
import time
from pathlib import Path
import numpy as np
from app.config import (
    EURI_API_KEY,
    EURI_BASE_URL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    EMBEDDING_PROVIDER,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    EMBEDDING_BATCH_SIZE,
)

if EMBEDDING_PROVIDER == "gemini":
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing from .env")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GEMINI_API_KEY)
    ACTIVE_MODEL = GEMINI_MODEL
elif EMBEDDING_PROVIDER == "euri":
    if not EURI_API_KEY:
        raise ValueError("EURI_API_KEY is missing from .env")
    from openai import OpenAI

    client = OpenAI(
        api_key=EURI_API_KEY,
        base_url=EURI_BASE_URL.rstrip("/"),
        max_retries=5,
        timeout=60.0,
    )
    ACTIVE_MODEL = EMBEDDING_MODEL
else:
    raise ValueError("EMBEDDING_PROVIDER must be 'gemini' or 'euri'")


def _embed_batch(texts, attempts=6):
    """Embed one batch, retrying temporary API errors (429 and 5xx) with backoff."""
    for attempt in range(attempts):
        try:
            return _embed_batch_once(texts)
        except Exception as error:
            status = getattr(error, "code", None) or getattr(error, "status_code", None)
            temporary = status == 429 or (isinstance(status, int) and status >= 500)
            if not temporary or attempt == attempts - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"Temporary API error ({status}); retrying in {wait}s", flush=True)
            time.sleep(wait)


def _embed_batch_once(texts):
    if EMBEDDING_PROVIDER == "gemini":
        response = client.models.embed_content(
            model=ACTIVE_MODEL,
            contents=[
                types.Content(parts=[types.Part.from_text(text=text)])
                for text in texts
            ],
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSION),
        )
        values = [item.values for item in response.embeddings]
    else:
        response = client.embeddings.create(model=ACTIVE_MODEL, input=texts)
        ordered = sorted(response.data, key=lambda item: item.index)
        values = [item.embedding for item in ordered]
    vectors = np.asarray(values, dtype=np.float32)
    if len(vectors) != len(texts):
        raise RuntimeError("Embedding count does not match input count")
    if not np.isfinite(vectors).all():
        raise ValueError("Embedding response contains invalid values")
    return vectors


def generate_embeddings(documents, checkpoint_path=None):
    """Embed ordered batches, optionally resuming from a durable checkpoint."""
    if checkpoint_path is None:
        all_embeddings = []
        starts = range(0, len(documents), EMBEDDING_BATCH_SIZE)
        for start in starts:
            batch = documents[start : start + EMBEDDING_BATCH_SIZE]
            vectors = _embed_batch(batch)
            all_embeddings.extend(vectors)
            print(f"Generated {len(all_embeddings)} / {len(documents)} embeddings", flush=True)
        return np.asarray(all_embeddings, dtype=np.float32)

    checkpoint_path = Path(checkpoint_path)
    manifest_path = checkpoint_path.with_suffix(".json")
    fingerprint = hashlib.sha256("\0".join(documents).encode("utf-8")).hexdigest()
    model_identity = f"{EMBEDDING_PROVIDER}:{ACTIVE_MODEL}"
    completed = 0
    if checkpoint_path.exists() and manifest_path.exists():
        state = json.loads(manifest_path.read_text(encoding="utf-8"))
        if state.get("fingerprint") != fingerprint or state.get("model") != model_identity:
            raise ValueError("Embedding checkpoint belongs to different source text or model; remove it before starting over.")
        matrix = np.load(checkpoint_path, mmap_mode="r+")
        completed = int(state.get("completed", 0))
        if matrix.shape != (len(documents), EMBEDDING_DIMENSION) or not 0 <= completed <= len(documents):
            raise ValueError("Embedding checkpoint has an invalid shape or progress count")
        print(f"Resuming from {completed} / {len(documents)} saved embeddings", flush=True)
    elif checkpoint_path.exists() or manifest_path.exists():
        raise ValueError("Incomplete embedding checkpoint metadata; remove both checkpoint files before restarting.")
    else:
        matrix = np.lib.format.open_memmap(
            checkpoint_path, mode="w+", dtype=np.float32,
            shape=(len(documents), EMBEDDING_DIMENSION)
        )
        state = {"fingerprint": fingerprint, "model": model_identity, "completed": 0}
        manifest_path.write_text(json.dumps(state), encoding="utf-8")

    for start in range(completed, len(documents), EMBEDDING_BATCH_SIZE):
        batch = documents[start : start + EMBEDDING_BATCH_SIZE]
        vectors = _embed_batch(batch)
        if vectors.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(f"{EMBEDDING_PROVIDER} returned {vectors.shape[1]} dimensions; expected {EMBEDDING_DIMENSION}")
        end = start + len(vectors)
        matrix[start:end] = vectors
        matrix.flush()
        state["completed"] = end
        temporary_manifest = manifest_path.with_suffix(".json.tmp")
        temporary_manifest.write_text(json.dumps(state), encoding="utf-8")
        temporary_manifest.replace(manifest_path)
        print(f"Generated {end} / {len(documents)} embeddings", flush=True)

    return matrix


def generate_query_embedding(query):
    """Embed one query through the same EURI model and endpoint."""
    return _embed_batch([query])[0]
