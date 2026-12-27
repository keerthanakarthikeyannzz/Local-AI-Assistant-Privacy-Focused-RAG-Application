"""Build the ranked university workbook from university_research/universities.csv."""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook

from metrics import style

ROOT = Path(__file__).parent
WEIGHTS = {"ai_programmes": .25, "student_strength": .20, "ai_infrastructure": .20,
           "industry": .15, "tech_adoption": .10, "research": .10}
NA = "Information unavailable"


def main():
    df = pd.read_csv(ROOT / "university_research" / "universities.csv", keep_default_na=False, dtype=str)
    records = df.to_dict("records")
    for r in records:
        for k in WEIGHTS:
            raw = r[f"{k}_score"].strip()
            score = float(raw) if raw else 0.0
            if not 0 <= score <= 10:
                raise SystemExit(f"{r['name']}: {k} score must be 0-10.")
            if score and not r[f"{k}_url"].startswith("http"):
                raise SystemExit(f"{r['name']}: {k} has a score but no source URL.")
            r[f"{k}_score"] = score
        r["total"] = sum(r[f"{k}_score"] * w for k, w in WEIGHTS.items())
        r["gaps"] = sum(not r[f"{k}_url"] for k in WEIGHTS)
    records.sort(key=lambda r: -r["total"])

    wb = Workbook()
    ws = wb.active
    ws.title = "Ranking"
    titles = [k.replace("_", " ").title() for k in WEIGHTS]
    ws.append(["Rank", "University", "Location", "Students"] + [t + " (0-10)" for t in titles]
              + ["Weighted total", "Criteria without source"])
    last = len(records) + 1
    for i, r in enumerate(records, start=2):
        total = "=" + "+".join(f"{c}{i}*Method!$B${n}" for n, c in enumerate("EFGHIJ", start=2))
        ws.append([f"=RANK(K{i},$K$2:$K${last})", r["name"], r["location"] or NA,
                   r["student_population"] or NA] + [r[f"{k}_score"] for k in WEIGHTS] + [total, r["gaps"]])
        ws.cell(i, 11).number_format = "0.00"
    style(ws, [8, 45, 22, 18, 14, 14, 14, 14, 14, 14, 14, 14])

    ev = wb.create_sheet("Evidence")
    ev.append(["University", "Criterion", "Evidence", "Source URL"])
    for r in records:
        for k, t in zip(WEIGHTS, titles):
            ev.append([r["name"], t, r[f"{k}_evidence"] or NA, r[f"{k}_url"] or NA])
    style(ev, [45, 22, 70, 60])

    m = wb.create_sheet("Method")
    m.append(["Criterion", "Weight"])
    for t, w in zip(titles, WEIGHTS.values()):
        m.append([t, w])
        m.cell(m.max_row, 2).number_format = "0%"
    m.append(["Scores are 0-10 and need a public source URL. Missing data scores 0 and is flagged, "
              "so a low total can mean missing evidence rather than a weak university."])
    style(m, [60, 12])
    wb.save(ROOT / "reports" / "university_ranking.xlsx")
    if all(r["total"] == 0 for r in records):
        print("WARNING: no scores entered yet. This ranking is only a blank template.")
    print("Saved reports/university_ranking.xlsx")


if __name__ == "__main__":
    main()
