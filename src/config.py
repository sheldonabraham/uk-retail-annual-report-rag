"""All settings in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "data" / "reports"          # the annual report PDFs
PAGES_DIR = ROOT / "data" / "pages"              # extracted text, one JSON file per report
INDEX_DIR = ROOT / "data" / "index"              # search indexes
RESULTS_DIR = Path(os.environ.get("RAG_RESULTS_DIR", ROOT / "results"))   # the smoke test redirects this

# Each report: company name, the year label used in file names, and the period it covers.
# Retailers' financial years end at different times, so "2026" means a different period for each.
REPORTS = {
    "tesco_2026":      {"company": "Tesco",         "fy": "2025/26", "period_end": "28 February 2026 (53 weeks)"},
    "tesco_2025":      {"company": "Tesco",         "fy": "2024/25", "period_end": "22 February 2025"},
    "sainsburys_2026": {"company": "Sainsbury's",   "fy": "2025/26", "period_end": "28 February 2026"},
    "sainsburys_2025": {"company": "Sainsbury's",   "fy": "2024/25", "period_end": "1 March 2025"},
    "mands_2026":      {"company": "Marks & Spencer", "fy": "2025/26", "period_end": "28 March 2026"},
    "mands_2025":      {"company": "Marks & Spencer", "fy": "2024/25", "period_end": "29 March 2025"},
    "next_2026":       {"company": "NEXT",          "fy": "year to January 2026", "period_end": "31 January 2026"},
    "next_2025":       {"company": "NEXT",          "fy": "year to January 2025", "period_end": "25 January 2025"},
}

# Chunking: roughly 300-400 words per chunk, with a little overlap so sentences cut at a
# boundary still appear whole in one chunk. Tables are kept whole where possible.
CHUNK_CHARS = 1800
CHUNK_OVERLAP = 200

# Retrieval
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # small, free, runs on a laptop CPU
TOP_K = 6                                # chunks passed to the LLM per question
RRF_K = 60                               # standard constant for combining two rankings

# Answering (Groq free tier). Key from the GROQ_API_KEY environment variable.
LLM_MODEL = "openai/gpt-oss-120b"
LLM_MAX_TOKENS = 1200
LLM_REQUESTS_PER_MINUTE = 20
LLM_CACHE = ROOT / "data" / "llm_cache.jsonl"
