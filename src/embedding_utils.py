"""Text embedding helpers.

Modes:
- sbert: SentenceTransformer embeddings, aligned with Flamingo's semantic matching.
- tfidf: lightweight local fallback for smoke tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RankedResult:
    index: int
    score: float


class TextEncoder:
    def __init__(self, model_name: str, mode: str = "sbert"):
        self.model_name = model_name
        self.mode = mode
        self.model = None
        self.vectorizer = None
        if mode == "sbert":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("Install sentence-transformers or run with --embedder tfidf") from exc
            self.model = SentenceTransformer(model_name)
        elif mode == "tfidf":
            self.vectorizer = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        else:
            raise ValueError("mode must be 'sbert' or 'tfidf'")

    def fit(self, texts: List[str]):
        if self.mode == "tfidf":
            self.vectorizer.fit(["" if t is None else str(t) for t in texts])
        return self

    def encode(self, texts: List[str]):
        texts = ["" if t is None else str(t) for t in texts]
        if self.mode == "sbert":
            return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64)
        return self.vectorizer.transform(texts)


def topk(query_embedding, candidate_embeddings, k: int) -> List[RankedResult]:
    scores = cosine_similarity(query_embedding, candidate_embeddings)[0]
    k = min(k, len(scores))
    idxs = np.argsort(scores)[::-1][:k]
    return [RankedResult(index=int(i), score=float(scores[i])) for i in idxs]
