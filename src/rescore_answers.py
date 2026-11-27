"""Re-score saved answers after correcting the test set's answer keys. No LLM calls.

Uses results/answers.csv and the current eval/questions.jsonl. Citations are checked at
page level: a citation counts if the cited page is a listed source page or its text
contains one of the key figures.

Run:  python -m src.rescore_answers            (rewrites answers.csv and answers_summary.csv)
"""
import json

import pandas as pd

from src import config
from src.eval_answers import looks_refused_text
from src.eval_retrieval import load_questions
from src.scoring import has_term

FY_TO_REPORT = {(r["company"], r["fy"]): rid for rid, r in config.REPORTS.items()}


def page_text(report: str, page: int, cache={}) -> str:
    if report not in cache:
        pages = json.loads((config.PAGES_DIR / "plain" / f"{report}.json").read_text(encoding="utf-8"))
        cache[report] = {p["page"]: p["text"] for p in pages}
    return cache[report].get(page, "")


def parse_citations(cell) -> list[tuple[str, int]]:
    out = []
    if not isinstance(cell, str) or not cell.strip():
        return out
    for part in cell.split(";"):
        part = part.strip()
        head, _, page = part.rpartition(" p")
        for (company, fy), rid in FY_TO_REPORT.items():
            if head == f"{company} {fy}":
                out.append((rid, int(page)))
    return out


def main():
    df = pd.read_csv(config.RESULTS_DIR / "answers.csv")
    questions = {q["id"]: q for q in load_questions()}
    for i, row in df.iterrows():
        q = questions[row["id"]]
        answer = "" if pd.isna(row["answer"]) else str(row["answer"])
        refused = looks_refused_text(answer)
        if q["type"] == "unanswerable":
            df.at[i, "correct"] = refused
            continue
        df.at[i, "correct"] = (not refused) and all(has_term(answer, m) for m in q["must_include"])
        gold = {(s["report"], p) for s in q["sources"] for p in s["pages"]}
        cites = parse_citations(row["citations"])
        df.at[i, "citation_ok"] = any(
            c in gold or any(has_term(page_text(*c), m) for m in q["must_include"]) for c in cites)
        df.at[i, "reference_answer"] = q["reference_answer"]
    df.to_csv(config.RESULTS_DIR / "answers.csv", index=False)

    ans, unans = df[df.type != "unanswerable"], df[df.type == "unanswerable"]
    summary = pd.read_csv(config.RESULTS_DIR / "answers_summary.csv").iloc[0].to_dict()
    summary.update({
        "answer_accuracy": ans.correct.astype(bool).mean(),
        "citation_accuracy": ans.citation_ok.astype(bool).mean(),
        "correct_refusal_rate": unans.correct.astype(bool).mean(),
    })
    for t in ["fact", "explanation", "comparison"]:
        sub = df[df.type == t]
        if len(sub):
            summary[f"accuracy_{t}"] = sub.correct.astype(bool).mean()
    pd.DataFrame([summary]).to_csv(config.RESULTS_DIR / "answers_summary.csv", index=False)
    for k, v in summary.items():
        print(f"{k:26s} {v:.2f}" if isinstance(v, float) else f"{k:26s} {v}")


if __name__ == "__main__":
    main()
