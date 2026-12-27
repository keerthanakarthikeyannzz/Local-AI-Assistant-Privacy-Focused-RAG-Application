"""RAM sampling, and the report builder. After grading both runs: python metrics.py"""
import threading
from pathlib import Path

import pandas as pd
import psutil
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).parent


def ram_mb() -> float:
    """Resident memory of this process plus all Ollama processes."""
    total = psutil.Process().memory_info().rss
    for p in psutil.process_iter(["name", "memory_info"]):
        if "ollama" in (p.info["name"] or "").lower() and p.info["memory_info"]:
            total += p.info["memory_info"].rss
    return total / 1024**2


class PeakRAM:
    def __enter__(self):
        self.peak, self._stop = ram_mb(), threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self):
        while not self._stop.wait(0.2):
            self.peak = max(self.peak, ram_mb())

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()


def style(ws, widths):
    for row in ws.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", bold=cell.row == 1)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor="D9E1F2")
    for i, width in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = width
    ws.freeze_panes = "B2"


def load(label: str) -> pd.DataFrame:
    path = ROOT / "evaluation" / f"results_{label}.xlsx"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run evaluation.py first.")
    df = pd.read_excel(path, keep_default_na=False)
    for col in ("Correct", "Hallucination"):
        df[col] = df[col].astype(str).str.strip().str.upper()
        if not df[col].isin(["Y", "N"]).all():
            raise SystemExit(f"Fill every '{col}' cell in {path.name} with Y or N.")
    return df


def build_report():
    runs = {"Before": load("before"), "After": load("after")}
    wb = Workbook()
    summary = wb.active
    summary.title = "Comparison"
    summary.append(["Metric", "Before", "After", "Change"])
    cols = list(runs["Before"].columns)
    for name, df in runs.items():
        ws = wb.create_sheet(name)
        ws.append(cols)
        for row in df.itertuples(index=False):
            ws.append(list(row))
        style(ws, [8, 13, 40, 35, 45, 13, 13, 13, 12, 12, 14, 14, 14])

    def rng(sheet, col):
        letter = chr(65 + cols.index(col))
        return f"{sheet}!${letter}$2:${letter}${len(runs[sheet]) + 1}"

    def rate(s, col, category=None):
        if category:
            return (f'=IFERROR(COUNTIFS({rng(s,"Category")},"{category}",{rng(s,col)},"Y")/'
                    f'COUNTIF({rng(s,"Category")},"{category}"),0)')
        return f'=COUNTIF({rng(s,col)},"Y")/{len(runs[s])}'

    rows = [("Overall accuracy", "Correct", None), ("Easy accuracy", "Correct", "easy"),
            ("Hard accuracy", "Correct", "hard"),
            ("Correct rejection rate", "Correct", "unavailable"),
            ("Hallucination rate", "Hallucination", None)]
    for title, col, cat in rows:
        summary.append([title, rate("Before", col, cat), rate("After", col, cat)])
    summary.append(["Average response time (s)", f"=AVERAGE({rng('Before','Seconds')})",
                    f"=AVERAGE({rng('After','Seconds')})"])
    summary.append(["Peak RAM (MB)", f"=MAX({rng('Before','Peak RAM MB')})",
                    f"=MAX({rng('After','Peak RAM MB')})"])
    summary.append(["Chunk size (words)", int(runs["Before"]["Chunk size"].iloc[0]),
                    int(runs["After"]["Chunk size"].iloc[0])])
    for r in range(2, 9):
        summary.cell(r, 4, f"=C{r}-B{r}")
        for c in (2, 3, 4):
            summary.cell(r, c).number_format = "0.0%" if r <= 6 else "0.0"
    style(summary, [30, 14, 14, 14])

    fails = wb.create_sheet("Worst failures")
    fails.append(["ID", "Question", "Expected", "Generated", "Likely cause", "Fix"])
    df = runs["After"]
    bad = df[(df["Correct"] == "N") | (df["Hallucination"] == "Y")]
    for _, r in bad.sort_values(["Hallucination", "Correct"], ascending=[False, True]).head(3).iterrows():
        found = str(r["Expected page"]).split(".")[0] in str(r["Retrieved pages"]).split(", ")
        if r["Category"] == "unavailable":
            cause, fix = "Model answered without support", "Raise MIN_SCORE; tighten the system prompt"
        elif not found:
            cause, fix = "Retrieval missed the expected page", "Add hybrid keyword search or a reranker"
        else:
            cause, fix = "Page retrieved but answer wrong", "Send fewer, cleaner passages; try overlap or prompt changes"
        fails.append([r["ID"], r["Question"], r["Expected answer"], r["Generated answer"], cause, fix])
    style(fails, [8, 40, 35, 45, 34, 45])

    out = ROOT / "reports" / "evaluation_report.xlsx"
    wb.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_report()
