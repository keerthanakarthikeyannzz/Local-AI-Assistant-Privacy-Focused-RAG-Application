"""Local sentence embeddings (downloaded once, then loaded from cache)."""
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self):
        try:
            self.model = SentenceTransformer(MODEL_NAME, local_files_only=True)
        except Exception:  # first run only
            self.model = SentenceTransformer(MODEL_NAME)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query:
            texts = [QUERY_PREFIX + t for t in texts]
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")
