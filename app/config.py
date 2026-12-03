"""Environment-backed project settings."""

import os
from dotenv import load_dotenv

load_dotenv()

EURI_API_KEY = os.getenv("EURI_API_KEY")
EURI_BASE_URL = os.getenv("EURI_BASE_URL", "https://api.euron.one/api/v1/euri")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_PROVIDER = os.getenv(
    "EMBEDDING_PROVIDER", "gemini" if GEMINI_API_KEY else "euri"
).lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", os.getenv("EURI_EMBEDDING_MODEL", "gemini-embedding-2"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-embedding-2")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "3072"))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
DATASET_SIZE = int(os.getenv("DATASET_SIZE", "10000"))
TOP_K = int(os.getenv("TOP_K", "5"))

