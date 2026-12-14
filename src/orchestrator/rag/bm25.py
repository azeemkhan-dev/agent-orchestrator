"""Okapi BM25 over an in-memory inverted index."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from orchestrator.rag.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.ids: list[str] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._total_len = 0

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, ids: list[str], texts: list[str]) -> None:
        for item_id, text in zip(ids, texts, strict=True):
            index = len(self.ids)
            terms = Counter(tokenize(text))
            self.ids.append(item_id)
            length = sum(terms.values())
            self.doc_len.append(length)
            self._total_len += length
            for term, tf in terms.items():
                self.postings[term].append((index, tf))

    def idf(self, term: str) -> float:
        """Lucene-style IDF: always positive, even for very common terms."""
        n = len(self.ids)
        df = len(self.postings.get(term, ()))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        avg_len = self._total_len / len(self.ids) or 1.0
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for index, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[index] / avg_len)
                scores[index] += idf * tf * (self.k1 + 1) / (tf + norm)
        best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(self.ids[i], s) for i, s in best]

    # --- persistence (plain JSON, never pickle) ---------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1, "b": self.b, "ids": self.ids, "doc_len": self.doc_len,
            "postings": {t: p for t, p in self.postings.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BM25Index:
        index = cls(k1=data["k1"], b=data["b"])
        index.ids = list(data["ids"])
        index.doc_len = list(data["doc_len"])
        index._total_len = sum(index.doc_len)
        for term, postings in data["postings"].items():
            index.postings[term] = [(int(i), int(tf)) for i, tf in postings]
        return index
