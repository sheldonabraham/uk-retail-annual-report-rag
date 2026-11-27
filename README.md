# UK Retail Annual Report Assistant (RAG)

Ask questions about the annual reports of four UK retailers (Tesco, Sainsbury's, Marks & Spencer and
NEXT, two years each) and get answers with the exact report and page cited. If the reports don't
contain the answer, the assistant says so instead of guessing.

```
Q: What profit guidance did Sainsbury's give for 2026/27?
A: Sainsbury's expects to deliver total underlying operating profit of between £975 million and
   £1,075 million in 2026/27 [S1]
   [S1] Sainsbury's, Annual Report 2025/26, page 37
```

## Results

Tested on 40 questions written and checked against the reports: 31 facts, 3 "why" questions,
2 comparisons and 4 questions the reports can't answer.

| Measure | Result |
|---|---|
| **Answers correct** (all key figures right) | **97%** (35 of 36) |
| **Citations pointing to a page that contains the answer** | **100%** |
| **Unanswerable questions correctly refused** | **4 of 4** |
| Answerable questions wrongly refused | 0 |
| Average time per answer | 18 s (free tier, rate-limited) |
| Average tokens per question | ~3,000 |

![Retrieval results](docs/retrieval_chart.png)

### What made the difference: search

The LLM can only be as good as the passages it is given, so I measured search on its own first:
does the top 6 contain the answer's key figures, from the right report?

| Search method | No filter | With company + year filter |
|---|---|---|
| Keyword (BM25) | 53% | **94%** |
| Meaning (embeddings) | 61% | 83% |
| Keyword + meaning (hybrid) | **75%** | **94%** |

*Plain-text extraction. Table-aware extraction results are in `results/retrieval_comparison.csv`.*

1. **A simple company and year filter was the biggest single improvement** (53% to 94% for keyword
   search). Annual reports from four retailers over two years use almost identical language, so without
   it a question about Tesco's 2025/26 profit pulls in Sainsbury's pages and last year's Tesco report.
   The filter reads the company and year from the question; it knows "next year" is not NEXT plc.
2. **Without the filter, combining keyword and meaning search beat either alone** (75% vs 53% and 61%).
   Meaning search found Sainsbury's profit outlook even though the report never uses the word "guidance".
3. **With the filter on, meaning search alone got worse, and hybrid matched keyword** (83% and 94%).
   Once the search is narrowed to the right company and year, exact matching on figures and financial
   terms is very strong, and meaning search adds passages that are on topic but lack the numbers.
   The final system uses hybrid + filter: same score as keyword alone, and better at ranking the exact
   page (MRR 0.26 vs 0.24) and at paraphrased questions.

## How it works

```mermaid
flowchart LR
    A[8 annual report PDFs] --> B[Extract text per page]
    B --> C[Chunks with company, year and page label]
    C --> D[(Keyword index + embeddings)]
    Q[Question] --> F{Company / year filter}
    F --> D
    D --> E[Top 6 passages]
    E --> G[LLM answers only from passages, cites S1..S6]
    G --> H[Answer with report + page citations, or a refusal]
```

1. **Extract** each page's text with PyMuPDF. A second, table-aware extraction (pymupdf4llm) rebuilds
   tables as rows (`Retail (exc. fuel) | 29,992 | 28,754 | 4.3`) so labels stay next to their numbers.
2. **Chunk** each page into ~300-word pieces that never cross a page boundary, so every chunk has one
   page to cite. Each chunk starts with a label: `[Tesco | Annual Report 2025/26 | page 7]`. Reports
   rarely repeat the company name, so without the label "operating profit rose 10.1%" has no owner.
3. **Search** with BM25 keywords and `BAAI/bge-small-en-v1.5` embeddings, combined with Reciprocal
   Rank Fusion. Questions naming two companies get an equal share of results per company; otherwise one
   company's pages crowded out the other.
4. **Answer** with `openai/gpt-oss-120b` on Groq's free tier. Passages are numbered [S1] to [S6] and
   the model must cite those numbers; the code maps them to company and page, so a citation can never
   point to a page that wasn't retrieved.

With about 6,000 chunks, comparing a question against every embedding takes milliseconds, so vectors
are kept in a NumPy array rather than a separate vector database.

## Traps in the data, and how the test set handles them

- **Restated figures.** Sainsbury's 2025/26 report gives underlying profit before tax of £718m, "up
  1.3%", but the 2024/25 report gave that year as £761m: the comparative was restated. M&S's 2025 report
  shows profit before adjusting items of £875.5m; the 2026 report shows the prior year's adjusted
  profit as £881.1m. Each test answer records which report it comes from.
- **Different financial years.** Tesco's 2025/26 year was 53 weeks to 28 February 2026; M&S's ends in
  March and NEXT's in January. The chunk labels carry each report's period.

## What failed and what I changed

- **Answer key too strict (my error, not the system's).** The first run marked "Tesco revenue £73,712m"
  wrong because the key expected "73.7". I corrected the key and re-scored from the saved answers
  (`src/rescore_answers.py`), with no new API calls.
- **Comparing figures on different bases (the one real error).** Asked whether Tesco or NEXT grew
  revenue faster, the system correctly said NEXT, but compared NEXT's 53-week statutory growth (12.8%)
  with Tesco's 52-week constant-currency growth (3.3%) instead of Tesco's statutory 5.4%. Tesco's
  results table shows all three side by side. A fix would be to prompt the model to state the basis
  of each figure in comparisons.
- **Comparison questions crowded out.** In early runs one company filled all six search results.
  Fixed by searching each named company separately and interleaving the results.
- **Tables flattened.** Plain extraction puts every table cell on its own line, separating "29,992" from
  "Retail (exc. fuel)". Table-aware extraction ranks the exact page higher (exact page in top 6: 47% vs
  42%) but found the answer's figures slightly less often (89% vs 94% with filters), so the final
  system uses plain text. With 36 questions that gap is two questions, so it is worth retesting on a
  larger set.
- **Exact-page scoring was misleading.** Headline figures appear on the highlights page, in the CEO
  letter, the financial review and the notes, so "did it find page 7?" undercounted. Retrieval is scored
  on whether the passages contain the answer's key figures; exact-page hits are reported alongside.

## Limitations

- 40 questions is a small test set: one question moves accuracy by about 3 points.
- Questions and answer keys were written by me from the reports; a second checker would make them stronger.
- Comparison questions (2 in the set) are the weakest area.
- The free Groq tier allows about 200,000 tokens a day, roughly 60 answered questions.

## Run it yourself

The report PDFs are not included (they are the companies' copyright). Download them from each
company's investor website and save them in `data/reports/` as `tesco_2026.pdf`, `tesco_2025.pdf`,
`sainsburys_2026.pdf`, `sainsburys_2025.pdf`, `mands_2026.pdf`, `mands_2025.pdf`, `next_2026.pdf`
and `next_2025.pdf`.

```bash
pip install -r requirements.txt
python -m src.extract              # text from every page (plain and table-aware)
python -m src.chunk --mode plain   # and --mode tables
python -m src.embed --mode plain   # downloads the embedding model the first time
python -m src.eval_retrieval       # score 12 search setups (no LLM, free)

export GROQ_API_KEY=your_key       # PowerShell: $env:GROQ_API_KEY="your_key"
python -m src.eval_answers         # answer and score the 40 questions
python -m src.answer "What was NEXT's profit before tax in the year to January 2026?"
```

On Windows, `RUN_SETUP.bat` and `RUN_ANSWERS.bat` do all of this; the second asks for the key without
showing it. `python tests/smoke_test.py` checks the pipeline end to end without a key or model download.

## Project structure

```
src/config.py           reports, chunk size, models
src/extract.py          PDF text per page, plain and table-aware
src/chunk.py            page-bounded chunks with company / year / page labels
src/embed.py            embeddings (bge-small) stored as a NumPy array
src/retrieve.py         keyword, meaning and hybrid search; company / year filter
src/answer.py           answers with numbered citations, refusals, caching, pacing
src/eval_retrieval.py   scores 12 search setups
src/eval_answers.py     scores answers, citations and refusals
src/rescore_answers.py  re-scores saved answers after fixing an answer key
src/check_llm.py        tests the Groq connection
eval/questions.jsonl    the 40 test questions, answers and source pages
```
