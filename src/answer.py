"""Step 4: answer a question using only the retrieved report pages, with citations.

The retrieved chunks are numbered [S1], [S2]... and the LLM must cite those numbers. The
code then maps them back to company, year and page, so citations always point to a real
page (the model can't invent a page number).

If the chunks don't contain the answer, the model must refuse rather than guess.

Groq free tier by default (GROQ_API_KEY). Answers are cached by model, prompt version,
question and retrieved chunks, so re-running an evaluation doesn't repeat calls.

Run:  python -m src.answer "What was Tesco's revenue in 2025/26?"
"""
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field

from src import config

SYSTEM_PROMPT = """You answer questions about UK retailers using ONLY the annual report extracts provided.

Rules:
- Use only facts stated in the extracts. Never use outside knowledge or guess.
- Quote figures exactly as written, with units and the period they cover. If the extracts give
  a figure and its change (for example "up 5.4%"), include both.
- Annual reports restate prior-year figures. If two extracts give different figures for the same
  period, say which report each comes from.
- Each company's financial year ends at a different date. Name the year as the report does.
- Cite every fact with the extract number in square brackets, e.g. [S2].
- If the extracts do not contain the answer, refuse: say the reports provided don't cover it.

Reply with JSON only:
{"answer": "your answer with [S#] citations", "sources": ["S2"], "refused": false}
For a refusal: {"answer": "The reports provided don't cover this.", "sources": [], "refused": true}"""

PROMPT_VERSION = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8]


@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    citations: list = field(default_factory=list)   # [{"label","report","company","fy","page"}]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None


def format_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        body = c["text"].split("\n", 1)[1] if c["text"].startswith("[") else c["text"]
        parts.append(f"[S{i}] {c['company']} | Annual Report {c['fy']} | page {c['page']}\n{body}")
    return "\n\n---\n\n".join(parts)


def _parse(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        raise ValueError(f"No JSON in reply: {str(raw)[:200]}")
    return json.loads(m.group(0))


class Answerer:
    def __init__(self, mock: bool = False):
        self.mock = mock or os.environ.get("MOCK_LLM") == "1"
        self.client = None
        if not self.mock:
            if not os.environ.get("GROQ_API_KEY"):
                raise RuntimeError('Set your key first. PowerShell: $env:GROQ_API_KEY="..."')
            import groq
            self.client = groq.Groq()
        self.min_gap = 60.0 / config.LLM_REQUESTS_PER_MINUTE
        self.last_call = 0.0
        self.cache = {}
        if config.LLM_CACHE.exists():
            for line in config.LLM_CACHE.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["value"]

    def _key(self, question, chunks):
        ids = "|".join(c["id"] for c in chunks)
        return hashlib.sha256(f"{config.LLM_MODEL}|{PROMPT_VERSION}|{question}|{ids}".encode()).hexdigest()

    def _call(self, question: str, context: str):
        if self.mock:   # for tests only: "answers" with the first extract
            return {"answer": "Mock answer [S1]", "sources": ["S1"], "refused": False}, 0, 0
        gap = time.monotonic() - self.last_call
        if gap < self.min_gap:
            time.sleep(self.min_gap - gap)
        self.last_call = time.monotonic()
        extra = {"reasoning_effort": "low"} if "gpt-oss" in config.LLM_MODEL else {}
        resp = self.client.chat.completions.create(
            model=config.LLM_MODEL, max_tokens=config.LLM_MAX_TOKENS, temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": f"Report extracts:\n\n{context}\n\nQuestion: {question}"}],
            extra_body=extra,
        )
        content = resp.choices[0].message.content
        if not content:
            raise ValueError("Empty reply (model may have run out of tokens while thinking)")
        return _parse(content), resp.usage.prompt_tokens, resp.usage.completion_tokens

    def answer(self, question: str, chunks: list[dict], retries: int = 3) -> Answer:
        key = self._key(question, chunks)
        if key in self.cache:
            return Answer(**self.cache[key])
        last_err = None
        for attempt in range(retries):
            try:
                start = time.perf_counter()
                data, tin, tout = self._call(question, format_context(chunks))
                labels = [s for s in data.get("sources", []) if re.fullmatch(r"S\d+", str(s))]
                labels += [l for l in re.findall(r"\[(S\d+)\]", data.get("answer", "")) if l not in labels]
                cites = []
                for label in labels:
                    i = int(label[1:]) - 1
                    if 0 <= i < len(chunks):
                        c = chunks[i]
                        cites.append({"label": label, "report": c["report"], "company": c["company"],
                                      "fy": c["fy"], "page": c["page"]})
                result = Answer(question, str(data.get("answer", "")), bool(data.get("refused", False)),
                                cites, tin, tout, time.perf_counter() - start)
                if not self.mock:
                    with config.LLM_CACHE.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "value": asdict(result)}, ensure_ascii=False) + "\n")
                    self.cache[key] = asdict(result)
                return result
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(getattr(exc, 'body', None) or exc)[:300]}"
                wait = 30 if "429" in str(exc) or "rate" in type(exc).__name__.lower() else 2 ** attempt
                print(f"  answer failed ({last_err}); retrying in {wait}s")
                time.sleep(wait)
        return Answer(question, "", False, [], error=last_err)


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m src.answer "your question"')
        return
    from src.retrieve import Retriever
    question = " ".join(sys.argv[1:])
    chunks = Retriever("tables", "hybrid", True).search(question)
    a = Answerer().answer(question, chunks)
    print("\n" + (a.answer or f"[error] {a.error}"))
    for c in a.citations:
        print(f"  [{c['label']}] {c['company']}, Annual Report {c['fy']}, page {c['page']}")


if __name__ == "__main__":
    main()
