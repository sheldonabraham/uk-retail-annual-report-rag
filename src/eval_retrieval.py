"""Measure retrieval alone: does the search find the right page? No LLM needed, so it's free.

For each answerable question:
  answer_found@k  the top k chunks contain the answer's key figures, from the right report(s)
  exact_page@k    the specific page listed in the test set is in the top k (stricter)
  MRR     1 / rank of the first right chunk (1.0 = always first), averaged
A comparison question counts as a hit only if EVERY report it needs is found.

Run:  python -m src.eval_retrieval                       (all variants that are available)
      python -m src.eval_retrieval --variants tables:hybrid:filters
"""
import argparse
import json

import pandas as pd

from src import config
from src.retrieve import Retriever
from src.scoring import has_term

ALL_VARIANTS = [f"{m}:{r}:{f}" for f in ("nofilters", "filters")
                for m in ("plain", "tables") for r in ("bm25", "dense", "hybrid")]


def load_questions():
    path = config.ROOT / "eval" / "questions.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def contains_answer(results: list[dict], q: dict, k: int) -> bool:
    """Answer found: every report the question needs appears in the top k, and every key
    figure in must_include appears in at least one of those chunks. Fairer than exact pages,
    because headline figures are repeated on several pages of a report."""
    top = results[:k]
    reports_needed = {s["report"] for s in q["sources"]}
    if not reports_needed <= {r["report"] for r in top}:
        return False
    text = " ".join(r["text"] for r in top if r["report"] in reports_needed)
    return all(has_term(text, m) for m in q["must_include"])


def score_question(results: list[dict], sources: list[dict], k: int):
    """Return (hit, reciprocal rank) for one question."""
    needed = {(s["report"], p) for s in sources for p in s["pages"]}
    reports_needed = {s["report"] for s in sources}
    found_reports, first_rank = set(), None
    for rank, r in enumerate(results[:k], start=1):
        if (r["report"], r["page"]) in needed:
            found_reports.add(r["report"])
            first_rank = first_rank or rank
    hit = found_reports == reports_needed
    return hit, (1.0 / first_rank if first_rank else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=ALL_VARIANTS)
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--embed-backend", default="st")
    args = ap.parse_args()

    questions = [q for q in load_questions() if q["sources"]]
    rows, detail = [], []
    for v in args.variants:
        mode, method, filt = v.split(":")
        try:
            r = Retriever(mode, method, filt == "filters", args.embed_backend)
        except FileNotFoundError as exc:
            print(f"skip {v}: {exc}")
            continue
        hits, rrs, answers = [], [], []
        for q in questions:
            res = r.search(q["question"], k=args.k)
            hit, rr = score_question(res, q["sources"], args.k)
            ans = contains_answer(res, q, args.k)
            hits.append(hit)
            rrs.append(rr)
            answers.append(ans)
            detail.append({"variant": v, "id": q["id"], "type": q["type"], "answer_found": ans, "hit": hit, "rr": round(rr, 3),
                           "top_pages": ", ".join(f"{x['report']} p{x['page']}" for x in res[:3])})
        rows.append({"variant": v, "questions": len(questions),
                     f"answer_found@{args.k}": sum(answers) / len(answers),
                     f"exact_page@{args.k}": sum(hits) / len(hits), "MRR_exact_page": sum(rrs) / len(rrs)})
        print(f"{v:28s} answer_found@{args.k}={sum(answers)/len(answers):.2f}  "
              f"exact_page@{args.k}={sum(hits)/len(hits):.2f}  MRR={sum(rrs)/len(rrs):.2f}")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "retrieval_comparison.csv", index=False)
    pd.DataFrame(detail).to_csv(config.RESULTS_DIR / "retrieval_detail.csv", index=False)


if __name__ == "__main__":
    main()
