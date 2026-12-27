"""Run the 25 questions.
python evaluation.py --pdf data/doc.pdf --chunk 180 --label before
python evaluation.py --pdf data/doc.pdf --chunk 320 --label after
"""
import argparse
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from embeddings import Embedder
from llm_engine import check_ollama, generate
from metrics import PeakRAM, style
from rag_pipeline import RAGPipeline

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--chunk", type=int, default=180)
    ap.add_argument("--label", choices=["before", "after"], required=True)
    args = ap.parse_args()

    q = pd.read_csv(ROOT / "evaluation" / "questions.csv", keep_default_na=False, dtype=str)
    counts = q["category"].value_counts().to_dict()
    if counts != {"easy": 10, "hard": 10, "unavailable": 5} or (q["question"].str.strip() == "").any() \
            or (q["expected_answer"].str.strip() == "").any():
        raise SystemExit("Fill questions.csv: 10 easy, 10 hard, 5 unavailable, each with an expected answer.")

    out = ROOT / "evaluation" / f"results_{args.label}.xlsx"
    if out.exists():
        raise SystemExit(f"{out.name} exists. Move it first so your grading is not overwritten.")

    check_ollama()
    rag = RAGPipeline(Embedder())
    rag.index(Path(args.pdf).read_bytes(), chunk_size=args.chunk)
    generate("Say ready.", [{"page": 1, "text": "ready"}])  # warm-up, not timed

    rows = []
    for i, item in enumerate(q.to_dict("records"), start=1):
        with PeakRAM() as ram:
            res = rag.ask(item["question"])
        rows.append({
            "ID": i, "Category": item["category"], "Question": item["question"],
            "Expected answer": item["expected_answer"], "Generated answer": res["answer"],
            "Expected page": item["expected_page"],
            "Retrieved pages": ", ".join(str(s["page"]) for s in res["sources"]),
            "Rejected": "Y" if res["rejected"] else "N", "Correct": "", "Hallucination": "",
            "Seconds": round(res["seconds"], 2), "Peak RAM MB": round(ram.peak), "Chunk size": args.chunk})
        print(f"{i}/25 {res['seconds']:.1f}s")

    pd.DataFrame(rows).to_excel(out, index=False)
    wb = load_workbook(out)
    style(wb.active, [8, 13, 40, 35, 45, 13, 13, 13, 12, 14, 12, 14, 12])
    wb.save(out)
    print(f"Saved {out}. Now fill Correct and Hallucination (Y/N).")


if __name__ == "__main__":
    main()
