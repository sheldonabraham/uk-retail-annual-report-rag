"""Step 3a: turn every chunk into an embedding (a list of numbers capturing its meaning).

Backends:
  st  : sentence-transformers with BAAI/bge-small-en-v1.5 (the real one). The model
        (~130 MB) downloads from Hugging Face the first time. Runs on a laptop CPU.
  lsa : TF-IDF + SVD. A crude stand-in used only by the smoke test, where the real
        model can't be downloaded. Never use it for reported results.

Vectors are stored as a NumPy array. With ~10,000 chunks, comparing a question against
every chunk takes milliseconds, so a separate vector database isn't needed at this size.

Run:  python -m src.embed               (embeds the "tables" chunks)
      python -m src.embed --mode plain
"""
import argparse
import json
import time

import numpy as np

from src import config

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, backend: str = "st", fit_texts: list[str] | None = None):
        self.backend = backend
        if backend == "st":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
        elif backend == "lsa":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(sublinear_tf=True, min_df=2)
            X = self.vec.fit_transform(fit_texts)
            self.svd = TruncatedSVD(n_components=min(128, X.shape[1] - 1), random_state=0).fit(X)
        else:
            raise ValueError(backend)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        if self.backend == "st":
            return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                     show_progress_bar=True, convert_to_numpy=True)
        v = self.svd.transform(self.vec.transform(texts))
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def encode_query(self, text: str) -> np.ndarray:
        if self.backend == "st":
            return self.model.encode(BGE_QUERY_PREFIX + text, normalize_embeddings=True)
        return self.encode_docs([text])[0]


def vectors_path(mode: str, backend: str):
    return config.INDEX_DIR / f"vectors_{mode}_{backend}.npy"


def load_vectors(mode: str, backend: str) -> np.ndarray:
    path = vectors_path(mode, backend)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found. Run: python -m src.embed --mode {mode}")
    return np.load(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plain", "tables"], default="tables")
    ap.add_argument("--backend", choices=["st", "lsa"], default="st")
    args = ap.parse_args()
    chunks = [json.loads(l) for l in
              (config.INDEX_DIR / f"chunks_{args.mode}.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = [c["text"] for c in chunks]
    start = time.time()
    vecs = Embedder(args.backend, fit_texts=texts).encode_docs(texts).astype(np.float32)
    np.save(vectors_path(args.mode, args.backend), vecs)
    print(f"Embedded {len(texts):,} chunks ({args.mode}, {args.backend}) in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
