"""Ties extraction, embedding, retrieval and generation together."""
import time

from llm_engine import REFUSAL, generate
from pdf_processor import chunk_pages, extract_pages
from vector_store import VectorStore

MIN_SCORE = 0.40  # below this nothing is relevant enough; tune on your own document


class RAGPipeline:
    def __init__(self, embedder):
        self.embedder = embedder
        self.store = None

    def index(self, data: bytes, chunk_size: int = 180, overlap: int = 40) -> dict:
        pages = extract_pages(data)
        chunks = chunk_pages(pages, chunk_size, overlap)
        self.store = VectorStore(self.embedder.encode([c["text"] for c in chunks]), chunks)
        return {"pages": len(pages), "chunks": len(chunks),
                "words": sum(len(p["text"].split()) for p in pages),
                "empty_pages": sum(not p["text"] for p in pages)}

    def ask(self, question: str, k: int = 4) -> dict:
        if self.store is None:
            raise RuntimeError("Process a document first.")
        if not question.strip():
            raise ValueError("The question is empty.")
        start = time.perf_counter()
        hits = self.store.search(self.embedder.encode([question], is_query=True), k)
        relevant = [h for h in hits if h["score"] >= MIN_SCORE]
        answer = generate(question, relevant) if relevant else REFUSAL
        rejected = REFUSAL.lower().rstrip(".") in answer.lower()
        return {"answer": REFUSAL if rejected else answer, "rejected": rejected,
                "sources": relevant or hits, "seconds": time.perf_counter() - start}
