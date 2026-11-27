"""Checks the pipeline runs end to end without the embedding model download or an API key:
uses the crude "lsa" embedder and a fake LLM. Results go to a temporary folder.

Run:  python tests/smoke_test.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    print(f"\n=== python -m {' '.join(args)}")
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["RAG_RESULTS_DIR"] = tmp
        os.environ["MOCK_LLM"] = "1"
        run("src.chunk", "--mode", "plain")
        run("src.embed", "--mode", "plain", "--backend", "lsa")
        run("src.eval_retrieval", "--variants", "plain:bm25:filters", "plain:hybrid:filters",
            "--embed-backend", "lsa")
        run("src.eval_answers", "--variant", "plain:hybrid:filters", "--embed-backend", "lsa",
            "--limit", "3", "--tag", "smoke")
        assert (Path(tmp) / "answers_smoke.csv").exists()
        assert (Path(tmp) / "retrieval_comparison.csv").exists()
    print("\nSMOKE TEST PASSED (scores above come from a fake LLM and mean nothing)")


if __name__ == "__main__":
    main()
