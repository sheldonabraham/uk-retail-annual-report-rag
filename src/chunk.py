"""Step 2: split each page into chunks small enough to search and to pass to the LLM.

Rules:
  - Chunks never cross a page boundary, so every chunk has one exact page to cite.
  - A Markdown table (lines starting with "|") is kept in one piece where it fits, so a
    row's label and its numbers stay together.
  - Each chunk starts with a short header naming the company, the financial year and the
    page. Annual reports rarely repeat the company name on every page, so without this a
    chunk saying "operating profit rose 10.1%" doesn't say whose profit it was.

Run:  python -m src.chunk                 (uses the "tables" extraction)
      python -m src.chunk --mode plain
"""
import argparse
import json
import re

from src import config


def header(report_id: str, page: int) -> str:
    r = config.REPORTS[report_id]
    return f"[{r['company']} | Annual Report {r['fy']} (period ended {r['period_end']}) | page {page}]"


def blocks(text: str) -> list[str]:
    """Split page text into paragraphs, keeping consecutive table lines together."""
    out, current, in_table = [], [], False
    for line in text.splitlines():
        is_table = line.lstrip().startswith("|")
        if is_table != in_table or (not line.strip() and not in_table):
            if current:
                out.append("\n".join(current).strip())
            current = []
            in_table = is_table
        if line.strip():
            current.append(line)
    if current:
        out.append("\n".join(current).strip())
    return [b for b in out if b]


def split_long(block: str, size: int) -> list[str]:
    """A block longer than one chunk: split tables by rows, prose by sentences."""
    if block.lstrip().startswith("|"):
        rows = block.splitlines()
        head = rows[:2] if len(rows) > 2 and set(rows[1].replace("|", "").strip()) <= set("-: ") else []
        pieces, cur = [], list(head)
        long_rows = []
        for row in rows[len(head):]:                  # cut a single over-long row (huge table cells)
            while len(row) > size:
                cut = row.rfind(" ", 0, size)
                cut = cut if cut > size // 2 else size
                long_rows.append(row[:cut])
                row = "|" + row[cut:]
            long_rows.append(row)
        for row in long_rows:
            if sum(len(r) for r in cur) + len(row) > size and len(cur) > len(head):
                pieces.append("\n".join(cur))
                cur = list(head)          # repeat the column headings in each piece
            cur.append(row)
        pieces.append("\n".join(cur))
        return pieces
    sentences = re.split(r"(?<=[.!?])\s+", block)
    pieces, cur = [], ""
    for s in sentences:
        if len(cur) + len(s) > size and cur:
            pieces.append(cur.strip())
            cur = ""
        cur += s + " "
    if cur.strip():
        pieces.append(cur.strip())
    # Text with no sentence breaks (lists, headings run together): cut at spaces
    out = []
    for p in pieces:
        while len(p) > size:
            cut = p.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        out.append(p)
    return out


def chunk_page(text: str, size=config.CHUNK_CHARS, overlap=config.CHUNK_OVERLAP) -> list[str]:
    parts = []
    for b in blocks(text):
        parts.extend(split_long(b, size) if len(b) > size else [b])
    chunks, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(p) > size:
            chunks.append(cur.strip())
            tail = cur[-overlap:] if not p.lstrip().startswith("|") else ""
            cur = (tail[tail.find(" ") + 1:] + "\n" if tail else "")
        cur += p + "\n\n"
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def build(mode: str) -> list[dict]:
    rows = []
    for report_id in config.REPORTS:
        path = config.PAGES_DIR / mode / f"{report_id}.json"
        if not path.exists():
            continue
        for page in json.loads(path.read_text(encoding="utf-8")):
            if len(page["text"].strip()) < 80:     # cover pages, blank pages
                continue
            for i, body in enumerate(chunk_page(page["text"])):
                r = config.REPORTS[report_id]
                rows.append({
                    "id": f"{report_id}:p{page['page']}:c{i}",
                    "report": report_id,
                    "company": r["company"],
                    "fy": r["fy"],
                    "page": page["page"],
                    "text": header(report_id, page["page"]) + "\n" + body,
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plain", "tables"], default="tables")
    args = ap.parse_args()
    rows = build(args.mode)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    out = config.INDEX_DIR / f"chunks_{args.mode}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    reports = sorted({r["report"] for r in rows})
    lens = sorted(len(r["text"]) for r in rows)
    print(f"{len(rows):,} chunks from {len(reports)} reports -> {out.name}; "
          f"median {lens[len(lens) // 2]} chars, max {lens[-1]}")


if __name__ == "__main__":
    main()
