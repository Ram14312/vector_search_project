"""Load the persisted embedding dataset used by the exercises."""

from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_FILE = DATA_DIR / "gemini_embeddings.npz"
QUERY_FILE = DATA_DIR / "query_vector.npy"
SOURCE_NAME = "Lantern Bay story corpus"


def load_dataset():
    """Return vectors, labels, IDs, query, and source description."""
    if not DATA_FILE.exists() or not QUERY_FILE.exists():
        raise FileNotFoundError(
            "Embeddings are missing. Add source documents and run "
            "python scripts/01_generate_embeddings.py first."
        )
    data = np.load(DATA_FILE, allow_pickle=False)
    source = str(data["source"]) if "source" in data else "saved vectors"
    if "synthetic" in source.lower():
        raise ValueError(
            "This saved dataset contains synthetic vectors. Run script 01 "
            "with a valid Gemini API key to create real embeddings."
        )
    return (data["vectors"].astype(np.float32), data["documents"],
            data["vector_ids"], np.load(QUERY_FILE).astype(np.float32),
            source)
