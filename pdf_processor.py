"""PDF text extraction and page-aware chunking."""
import fitz  # PyMuPDF


def extract_pages(data: bytes) -> list[dict]:
    """Return [{'page': n, 'text': str}] using 1-based PDF page numbers."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open PDF: {exc}") from exc
    with doc:
        if doc.needs_pass:
            raise ValueError("The PDF is password protected.")
        pages = [{"page": i, "text": " ".join(p.get_text("text", sort=True).split())}
                 for i, p in enumerate(doc, start=1)]
    if not any(p["text"] for p in pages):
        raise ValueError("No extractable text. This looks like a scanned PDF (OCR is not supported).")
    return pages


def chunk_pages(pages: list[dict], size: int = 180, overlap: int = 40) -> list[dict]:
    """Split each page into word windows. Chunks never cross pages, so citations stay exact."""
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than chunk size.")
    chunks = []
    for page in pages:
        words = page["text"].split()
        for start in range(0, len(words), size - overlap):
            chunks.append({"page": page["page"], "text": " ".join(words[start:start + size])})
            if start + size >= len(words):
                break
    return chunks
