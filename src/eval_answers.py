"""Score the full system: retrieval + LLM answer, against the test set.

For answerable questions:
  correct          every key figure in must_include appears in the answer
                   (alternatives allowed with "|", e.g. "7,004|7.0"; numbers must match whole,
                   so "0.8" does not match inside "10.8")
  false_refusal    the system refused although the answer was in the reports
  citation_ok      at least one citation points to a page that actually contains a key figure
For questions the reports can't answer:
  correct          the system refused

Uses the Groq free tier, roughly 3,000 tokens a question. Answers are cached, so a run
stopped by the daily limit carries on where it left off when run again.

Run:  python -m src.eval_answers                          (best retrieval setup)
      python -m src.eval_answers --variant tables:hybrid:nofilters --tag nofilters
"""
import argparse
import json
import re

import pandas as pd

from src import config
from src.answer import Answerer
from src.eval_retrieval import load_questions
from src.retrieve import Retriever
from src.scoring import has_term


def looks_refused_text(answer: str) -> bool:
    return bool(re.search(r"(don't|do not|does not) (cover|contain|include)|not (covered|provided)", answer, re.I))


def looks_refused(a) -> bool:
    return a.refused or looks_refused_text(a.answer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="auto",
                    help='"auto" = the setup with the best retrieval score in results/retrieval_comparison.csv')
    ap.add_argument("--embed-backend", default="st")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0, help="Only the first N questions (for a quick trial)")
    args = ap.parse_args()

    if args.variant == "auto":
        ranking = pd.read_csv(config.RESULTS_DIR / "retrieval_comparison.csv")
        score_col = next(c for c in ranking.columns if c.startswith("answer_found"))
        best = ranking.sort_values([score_col, "MRR_exact_page"], ascending=False).iloc[0]
        args.variant = best["variant"]
        print(f"Using the best retrieval setup: {args.variant} ({score_col} = {best[score_col]:.2f})")
    mode, method, filt = args.variant.split(":")
    retriever = Retriever(mode, method, filt == "filters", args.embed_backend)
    answerer = Answerer()
    questions = load_questions()
    if args.limit:
        questions = questions[:args.limit]

    rows, consecutive_errors = [], 0
    for q in questions:
        chunks = retriever.search(q["question"])
        a = answerer.answer(q["question"], chunks)
        if a.error:
            consecutive_errors += 1
            print(f"{q['id']}: ERROR {a.error}")
            if consecutive_errors >= 3:
                print("\nStopped after 3 errors in a row (often the Groq daily limit). "
                      "Answers so far are cached: run the same command again later to continue.")
                break
            continue
        consecutive_errors = 0
        refused = looks_refused(a)
        if q["type"] == "unanswerable":
            correct, citation_ok, false_refusal = refused, None, None
        else:
            correct = (not refused) and all(has_term(a.answer, m) for m in q["must_include"])
            false_refusal = refused
            by_label = {f"S{i}": c for i, c in enumerate(chunks, start=1)}
            gold = {(s["report"], p) for s in q["sources"] for p in s["pages"]}
            citation_ok = any(
                (c["report"], c["page"]) in gold
                or any(has_term(by_label[c["label"]]["text"], m) for m in q["must_include"])
                for c in a.citations
            ) if a.citations else False
        rows.append({
            "id": q["id"], "type": q["type"], "question": q["question"], "answer": a.answer,
            "citations": "; ".join(f"{c['company']} {c['fy']} p{c['page']}" for c in a.citations),
            "correct": correct, "citation_ok": citation_ok, "false_refusal": false_refusal,
            "input_tokens": a.input_tokens, "output_tokens": a.output_tokens,
            "latency_s": round(a.latency_s, 2), "reference_answer": q["reference_answer"],
        })
        mark = "OK " if correct else "XX "
        print(f"{mark}{q['id']} {q['question'][:70]}")

    if not rows:
        return
    df = pd.DataFrame(rows)
    sfx = f"_{args.tag}" if args.tag else ""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(config.RESULTS_DIR / f"answers{sfx}.csv", index=False)

    ans, unans = df[df.type != "unanswerable"], df[df.type == "unanswerable"]
    summary = {
        "variant": args.variant, "questions_scored": len(df), "of_total": len(questions),
        "answer_accuracy": ans.correct.mean() if len(ans) else None,
        "citation_accuracy": ans.citation_ok.mean() if len(ans) else None,
        "false_refusal_rate": ans.false_refusal.mean() if len(ans) else None,
        "correct_refusal_rate": unans.correct.mean() if len(unans) else None,
        "avg_tokens_per_question": (df.input_tokens + df.output_tokens).mean(),
        "avg_latency_s": df.latency_s.mean(),
    }
    for t in ["fact", "explanation", "comparison"]:
        sub = df[df.type == t]
        if len(sub):
            summary[f"accuracy_{t}"] = sub.correct.mean()
    pd.DataFrame([summary]).to_csv(config.RESULTS_DIR / f"answers_summary{sfx}.csv", index=False)
    print("\n" + "\n".join(f"{k:26s} {v:.2f}" if isinstance(v, float) else f"{k:26s} {v}"
                           for k, v in summary.items()))


if __name__ == "__main__":
    main()
