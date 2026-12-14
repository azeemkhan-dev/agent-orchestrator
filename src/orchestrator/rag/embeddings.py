"""Text embedders. `FastEmbedder` runs a small ONNX model on the CPU; `HashEmbedder` is a
deterministic stand-in for tests (no downloads). `CachedEmbedder` stores document vectors on
disk so re-running a benchmark does not re-embed the corpus."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from orchestrator.rag.text import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_queries(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Feature-hashed bag of words, L2-normalized. Not semantic: for tests only."""

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hash-{dim}"
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest[:4], "little") % self.dim] += (
                1.0 if digest[4] % 2 else -1.0
            )
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


class FastEmbedder:
    """Local ONNX embeddings via fastembed (default: BAAI/bge-small-en-v1.5, 384 dims)."""

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 16,  # small batches keep peak memory low on 8 GB machines
        threads: int | None = None,
    ) -> None:
        from fastembed import TextEmbedding  # optional dependency: pip install -e ".[rag]"

        self.name = model
        self._model = TextEmbedding(model_name=model, threads=threads)
        self._batch_size = batch_size
        self.dim = len(next(iter(self._model.query_embed(["probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.passage_embed(texts, batch_size=self._batch_size)
        return [v.tolist() for v in vectors]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.query_embed(texts)]


class CachedEmbedder:
    """Caches document embeddings on disk in shards of `shard_size` texts.

    Each shard is saved as soon as it is embedded, so an interrupted run (crash, Ctrl+C,
    low memory) resumes where it stopped instead of starting over.
    """

    def __init__(
        self,
        inner: Embedder,
        cache_dir: Path,
        shard_size: int = 256,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.cache_dir = cache_dir
        self.shard_size = shard_size
        self.on_progress = on_progress
        self.cached_shards = 0
        self.embedded_shards = 0

    @property
    def hit(self) -> bool:
        return self.cached_shards > 0 and self.embedded_shards == 0

    def _path(self, texts: list[str]) -> Path:
        digest = hashlib.sha256(self.name.encode())
        for text in texts:
            digest.update(hashlib.sha256(text.encode()).digest())
        slug = self.name.replace("/", "_")
        return self.cache_dir / f"emb-{slug}-{digest.hexdigest()[:16]}.npy"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.shard_size):
            shard = texts[start : start + self.shard_size]
            path = self._path(shard)
            if path.exists():
                array: Any = np.load(path, allow_pickle=False)
                self.cached_shards += 1
            else:
                array = np.asarray(self.inner.embed_documents(shard), dtype=np.float32)
                tmp = path.with_name(path.stem + ".tmp.npy")
                np.save(tmp, array, allow_pickle=False)
                tmp.replace(path)  # atomic: a half-written shard is never loaded
                self.embedded_shards += 1
            vectors.extend([float(x) for x in row] for row in array)
            if self.on_progress:
                self.on_progress(len(vectors), len(texts))
        return vectors

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_queries(texts)
