"""Step 3: find the chunks most likely to answer a question.

Three methods, so they can be compared:
  bm25    : keyword search. Good at exact terms and numbers ("operating profit", "29,992").
  dense   : meaning search with embeddings. Good at paraphrase ("why did profit fall?"
            finds "the decline was driven by...").
  hybrid  : both, combined with Reciprocal Rank Fusion (each chunk scores 1/(60 + rank)
            in each list; the scores are added). No tuning weights needed.

Optional metadata filter: if the question names a company or a year, only that company's
or year's reports are searched. "Next" is only treated as the company when written as
NEXT, Next plc, Next's, or capitalised mid-sentence, so "next year" is not a match.
"""
import json
import re

import numpy as np

from src import config

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set("the a an of and or in on to for by is are was were what how did does do which with "
           "from at as its it this that be has have had their there than".split())

COMPANY_PATTERNS = {
    "Tesco": [r"\btesco"],
    "Sainsbury's": [r"\bsainsbury"],
    "Marks & Spencer": [r"\bm\s?&\s?s\b", r"\bmarks\s*(and|&)\s*spencer", r"\bm and s\b"],
    "NEXT": [r"\bNEXT\b", r"\bNext plc\b", r"\bNext's\b", r"(?<=[a-z,] )Next\b"],
}


def tokenize(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())     # 29,992 -> 29992
    return [t for t in TOKEN_RE.findall(text) if t not in STOP]


def parse_filters(question: str) -> tuple[set, set]:
    """Return (companies, report years) mentioned in the question. Empty set = no filter."""
    companies = set()
    for name, patterns in COMPANY_PATTERNS.items():
        flags = 0 if name == "NEXT" else re.IGNORECASE
        if any(re.search(p, question, flags) for p in patterns):
            companies.add(name)
    years = set()
    q = question
    for fy, year in [(r"2025\s*/\s*(20)?26", "2026"), (r"2024\s*/\s*(20)?25", "2025")]:
        if re.search(fy, q):
            years.add(year)
            q = re.sub(fy, " ", q)
    if re.search(r"\b2026\b", q):
        years.add("2026")
    if re.search(r"\b2025\b", q):
        years.add("2025")
    return companies, years


class Retriever:
    def __init__(self, mode: str = "tables", method: str = "hybrid", use_filters: bool = True,
                 embed_backend: str = "st"):
        from rank_bm25 import BM25Okapi
        self.mode, self.method, self.use_filters = mode, method, use_filters
        path = config.INDEX_DIR / f"chunks_{mode}.jsonl"
        self.chunks = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.embedder = None
        if method in ("dense", "hybrid"):
            from src.embed import Embedder, load_vectors
            self.vectors = load_vectors(mode, embed_backend)
            self.embedder = Embedder(embed_backend, fit_texts=[c["text"] for c in self.chunks])

    def _allowed(self, question: str) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if not self.use_filters:
            return mask
        companies, years = parse_filters(question)
        if companies:
            mask &= np.array([c["company"] in companies for c in self.chunks])
        if years:
            mask &= np.array([c["report"].endswith(tuple(years)) for c in self.chunks])
        return mask if mask.any() else np.ones(len(self.chunks), dtype=bool)

    def _rank(self, scores: np.ndarray, allowed: np.ndarray, n: int) -> list[int]:
        scores = np.where(allowed, scores, -np.inf)
        top = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
        return [int(i) for i in top[np.argsort(-scores[top])] if np.isfinite(scores[i])]

    def search(self, question: str, k: int = config.TOP_K) -> list[dict]:
        """Comparison questions naming several companies get an equal share of results per
        company; otherwise one company's pages can crowd the other out entirely."""
        companies, _ = parse_filters(question) if self.use_filters else (set(), set())
        if len(companies) < 2:
            return self._search(question, k, self._allowed(question))
        base = self._allowed(question)
        per = max(3, -(-k // len(companies)))           # ceiling division, at least 3 each
        lists = []
        for name in sorted(companies):
            only = base & np.array([c["company"] == name for c in self.chunks])
            lists.append(self._search(question, per, only))
        merged = [c for group in zip(*lists) for c in group]     # interleave: A1, B1, A2, B2...
        merged += [c for lst in lists for c in lst if c not in merged]
        return merged[:max(k, per * len(companies))]

    def _search(self, question: str, k: int, allowed: np.ndarray) -> list[dict]:
        pool = max(k * 5, 30)
        rankings = []
        if self.method in ("bm25", "hybrid"):
            rankings.append(self._rank(self.bm25.get_scores(tokenize(question)), allowed, pool))
        if self.method in ("dense", "hybrid"):
            q = self.embedder.encode_query(question)
            rankings.append(self._rank(self.vectors @ q, allowed, pool))
        if len(rankings) == 1:
            order = rankings[0][:k]
        else:
            fused = {}
            for ranking in rankings:
                for rank, idx in enumerate(ranking):
                    fused[idx] = fused.get(idx, 0.0) + 1.0 / (config.RRF_K + rank + 1)
            order = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.chunks[i] for i in order]
