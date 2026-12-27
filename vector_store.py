"""FAISS cosine-similarity index (inner product on normalised vectors)."""
import faiss
import numpy as np

faiss.omp_set_num_threads(1)  # avoids OpenMP clashes with PyTorch on macOS


class VectorStore:
    def __init__(self, vectors: np.ndarray, chunks: list[dict]):
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks = chunks

    def search(self, query: np.ndarray, k: int = 4) -> list[dict]:
        scores, ids = self.index.search(query, min(k, len(self.chunks)))
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i >= 0]
