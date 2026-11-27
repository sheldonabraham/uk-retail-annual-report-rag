"""Step 1: pull the text out of each annual report, one record per page.

Two extraction modes, so the effect of each can be measured:
  plain   : PyMuPDF's raw text. Fast, but tables come out one cell per line, so a number
            can end up far away from the row it belongs to.
  tables  : pymupdf4llm, which rebuilds tables as Markdown rows
            ("Retail (exc. fuel) | 29,992 | 28,754 | 4.3"). Slower (~2 min per report).

Every page keeps its PDF page number, which is what citations point to.

Run:  python -m src.extract            (both modes, skips reports already done)
      python -m src.extract --mode plain
"""
import argparse
import json
import time

import pymupdf

from src import config


def extract_plain(path) -> list[dict]:
    doc = pymupdf.open(path)
    return [{"page": i + 1, "text": page.get_text()} for i, page in enumerate(doc)]


def extract_tables(path) -> list[dict]:
    import pymupdf4llm
    pages = pymupdf4llm.to_markdown(str(path), page_chunks=True, use_ocr=False, show_progress=False)
    return [{"page": p["metadata"]["page_number"], "text": p["text"]} for p in pages]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plain", "tables", "both"], default="both")
    ap.add_argument("--force", action="store_true", help="Re-extract even if output exists")
    args = ap.parse_args()
    modes = ["plain", "tables"] if args.mode == "both" else [args.mode]

    for mode in modes:
        out_dir = config.PAGES_DIR / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        for report_id in config.REPORTS:
            pdf = config.REPORTS_DIR / f"{report_id}.pdf"
            out = out_dir / f"{report_id}.json"
            if not pdf.exists():
                print(f"[{mode}] MISSING {pdf.name} - skipped")
                continue
            if out.exists() and not args.force:
                print(f"[{mode}] {report_id}: already extracted")
                continue
            start = time.time()
            pages = extract_plain(pdf) if mode == "plain" else extract_tables(pdf)
            out.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
            chars = sum(len(p["text"]) for p in pages)
            print(f"[{mode}] {report_id}: {len(pages)} pages, {chars:,} chars, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
