"""Second-stage re-ranking. A cross-encoder reads the query and each candidate together, which
is slower than comparing precomputed vectors but usually more precise, so it only re-orders the
top `depth` candidates of a first-stage ranking (BM25, dense or hybrid).

`CrossEncoderReranker` runs a small ONNX cross-encoder on the CPU; `OverlapReranker` is a
deterministic stand-in for tests (no downloads). `CachedReranker` stores scores on disk per
query so an interrupted benchmark resumes instead of starting over.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from orchestrator.rag.text import tokenize

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the query; higher is better. Same order as `texts`."""
        ...


class OverlapReranker:
    """Fraction of query tokens present in the text. Not a real model: for tests only."""

    name = "overlap"

    def score(self, query: str, texts: list[str]) -> list[float]:
        terms = set(tokenize(query))
        if not terms:
            return [0.0] * len(texts)
        return [len(terms & set(tokenize(text))) / len(terms) for text in texts]


class CrossEncoderReranker:
    """Local ONNX cross-encoder via fastembed (default: ms-marco-MiniLM-L-6-v2, ~80 MB)."""

    def __init__(
        self, model: str = DEFAULT_RERANK_MODEL, batch_size: int = 16, threads: int | None = None
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # pip install -e ".[rag]"

        self.name = model
        self._model = TextCrossEncoder(model_name=model, threads=threads)
        self._batch_size = batch_size

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._model.rerank(query, texts, batch_size=self._batch_size)]


class CachedReranker:
    """Caches scores on disk, one JSON file per (model, query), keyed by a hash of each text.

    Only texts not yet scored for that query are sent to the model, and each query's file is
    replaced atomically, so a killed run loses at most the query in progress.
    """

    def __init__(self, inner: Reranker, cache_dir: Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.cache_dir = cache_dir
        self.scored = 0  # texts sent to the model
        self.cached = 0  # texts answered from the cache

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _path(self, query: str) -> Path:
        digest = hashlib.sha256(f"{self.name}\n{query}".encode()).hexdigest()[:16]
        return self.cache_dir / f"rerank-{self.name.replace('/', '_')}-{digest}.json"

    def score(self, query: str, texts: list[str]) -> list[float]:
        path = self._path(query)
        cache: dict[str, float] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )
        keys = [self._hash(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in cache}
        if missing:
            new = self.inner.score(query, list(missing.values()))
            cache.update(zip(missing.keys(), new, strict=True))
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.json")
            tmp.write_text(json.dumps(cache), encoding="utf-8")
            tmp.replace(path)  # atomic: a half-written file is never read
        self.scored += len(missing)
        self.cached += len(texts) - len(missing)
        return [cache[k] for k in keys]


def rerank(
    query: str,
    ranked: Sequence[str],
    text_of: dict[str, str],
    reranker: Reranker,
    depth: int = 20,
) -> list[tuple[str, float]]:
    """Re-order the top `depth` ids of `ranked` by cross-encoder score.

    Ids below `depth` keep their first-stage order and follow the re-ranked head, so the
    list stays as long as the input and deep metrics (recall@100) remain comparable. Their
    scores sit below every head score; only the order is meaningful across the two parts.
    """
    head, tail = list(ranked[:depth]), list(ranked[depth:])
    scores = reranker.score(query, [text_of[d] for d in head])
    # Stable sort: ties keep their first-stage order.
    order = sorted(range(len(head)), key=lambda i: -scores[i])
    result = [(head[i], scores[i]) for i in order]
    floor = min(scores, default=0.0)
    result += [(d, floor - n) for n, d in enumerate(tail, start=1)]
    return result
