"""TF-IDF retrieval index over the supply-chain corpus.

Deliberately dependency-light: scikit-learn TF-IDF with word bigrams handles
domain terms and product names without a model download. Documents are built
from live database records by src/rag/documents.py.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("rag.retriever")


class RAGIndex:
    def __init__(self, docs: list[dict] | None = None):
        self.docs = docs or []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None

    def build(self, docs: list[dict]) -> "RAGIndex":
        self.docs = docs
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
                                          max_features=40000, stop_words="english")
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in docs])
        return self

    def search(self, query: str, k: int = 5, type_filter: str | None = None) -> list[dict]:
        if self.vectorizer is None or self.matrix is None:
            raise RuntimeError("index not built")
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self.matrix).ravel()
        out = []
        for i in np.argsort(-sims):
            if sims[i] <= 0:
                break
            if type_filter and self.docs[i]["type"] != type_filter:
                continue
            out.append({**self.docs[i], "score": round(float(sims[i]), 4)})
            if len(out) >= k:
                break
        return out

    def save(self, name: str = "rag_index") -> None:
        joblib.dump({"docs": self.docs, "vectorizer": self.vectorizer, "matrix": self.matrix},
                    settings.models_dir / f"{name}.joblib")

    @classmethod
    def load(cls, name: str = "rag_index") -> "RAGIndex":
        try:
            blob = joblib.load(settings.models_dir / f"{name}.joblib")
            idx = cls(blob["docs"])
            idx.vectorizer, idx.matrix = blob["vectorizer"], blob["matrix"]
            return idx
        except Exception as exc:  # unpickling across scikit-learn versions can fail
            corpus = settings.models_dir / "rag_corpus.json"
            if not corpus.exists():
                raise
            log.warning("rebuilding retrieval index from corpus (%s)", exc)
            return cls().build(json.loads(corpus.read_text()))


def main() -> dict:
    from src.rag.documents import build_corpus

    docs = build_corpus()
    idx = RAGIndex().build(docs)
    idx.save()
    (settings.models_dir / "rag_corpus.json").write_text(json.dumps(docs, indent=2))
    for q in ["highest risk suppliers", "stockout risk next month", "why did supplier risk increase",
              "alternative supplier for cleats", "which shipments will be late"]:
        print(q, "->", [h["id"] for h in idx.search(q, 3)])
    return {"documents": len(docs)}


if __name__ == "__main__":
    main()
