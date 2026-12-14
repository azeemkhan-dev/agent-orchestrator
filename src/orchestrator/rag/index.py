"""Hybrid index: BM25 + dense vectors in Qdrant, fused with RRF, results per document.

Documents can be split into chunks; search results are always collapsed back to documents
(each document keeps the rank of its best chunk), so metrics are computed per document.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from qdrant_client import QdrantClient, models

from orchestrator.rag.bm25 import BM25Index
from orchestrator.rag.embeddings import Embedder
from orchestrator.rag.fusion import reciprocal_rank_fusion
from orchestrator.rag.rerank import Reranker, rerank
from orchestrator.rag.text import chunk_words

Mode = Literal["bm25", "dense", "hybrid"]
COLLECTION = "chunks"


@dataclass
class Document:
    id: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    doc_id: str
    score: float
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Candidates:
    """Ranked document ids from each retriever, deep enough to fuse."""

    bm25: list[str]
    dense: list[str]

    def ranked(self, mode: Mode, rrf_k: int = 60) -> list[tuple[str, float]]:
        if mode == "bm25":
            return [(d, 1.0 / r) for r, d in enumerate(self.bm25, start=1)]
        if mode == "dense":
            return [(d, 1.0 / r) for r, d in enumerate(self.dense, start=1)]
        return reciprocal_rank_fusion([self.bm25, self.dense], k=rrf_k)


def _collapse(chunk_ids: Iterable[str], chunk_to_doc: dict[str, str]) -> list[str]:
    """Chunk ranking -> document ranking: each document keeps its best chunk's position."""
    seen: set[str] = set()
    docs: list[str] = []
    for chunk_id in chunk_ids:
        doc_id = chunk_to_doc[chunk_id]
        if doc_id not in seen:
            seen.add(doc_id)
            docs.append(doc_id)
    return docs


class HybridIndex:
    def __init__(
        self,
        embedder: Embedder,
        client: QdrantClient | None = None,
        chunk_size: int | None = 200,
        chunk_overlap: int = 40,
    ) -> None:
        self.embedder = embedder
        self.client = client or QdrantClient(location=":memory:")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.bm25 = BM25Index()
        self.chunk_to_doc: dict[str, str] = {}
        self.chunk_text: dict[str, str] = {}
        self.doc_meta: dict[str, dict[str, Any]] = {}
        self._next_point = 0
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(
                    size=embedder.dim, distance=models.Distance.COSINE
                ),
            )

    def __len__(self) -> int:
        return len(self.doc_meta)

    def add(self, documents: list[Document], batch_size: int = 256) -> None:
        chunk_ids: list[str] = []
        texts: list[str] = []
        for doc in documents:
            if doc.id in self.doc_meta:
                raise ValueError(f"duplicate document id {doc.id!r}")
            self.doc_meta[doc.id] = doc.meta
            pieces = (
                chunk_words(doc.text, self.chunk_size, self.chunk_overlap)
                if self.chunk_size
                else [doc.text]
            )
            for n, piece in enumerate(pieces):
                chunk_id = f"{doc.id}#{n}"
                self.chunk_to_doc[chunk_id] = doc.id
                self.chunk_text[chunk_id] = piece
                chunk_ids.append(chunk_id)
                texts.append(piece)
        if not texts:
            return

        self.bm25.add(chunk_ids, texts)
        vectors = self.embedder.embed_documents(texts)
        for start in range(0, len(texts), batch_size):
            points = [
                models.PointStruct(
                    id=self._next_point + i,
                    vector=vectors[start + i],
                    payload={"chunk_id": chunk_ids[start + i]},
                )
                for i in range(min(batch_size, len(texts) - start))
            ]
            self.client.upsert(COLLECTION, points=points)
            self._next_point += len(points)

    # --- search -----------------------------------------------------------------------------

    def candidates(
        self, query: str, depth: int = 100, query_vector: list[float] | None = None
    ) -> Candidates:
        """Top `depth` documents from each retriever. Chunks are over-fetched so that
        collapsing to documents still leaves about `depth` documents."""
        fetch = depth * 3 if self.chunk_size else depth
        bm25_chunks = [cid for cid, _ in self.bm25.search(query, fetch)]
        vector = query_vector or self.embedder.embed_queries([query])[0]
        result = self.client.query_points(COLLECTION, query=vector, limit=fetch)
        dense_chunks = [str(p.payload["chunk_id"]) for p in result.points if p.payload]
        return Candidates(
            bm25=_collapse(bm25_chunks, self.chunk_to_doc)[:depth],
            dense=_collapse(dense_chunks, self.chunk_to_doc)[:depth],
        )

    def search(
        self,
        query: str,
        k: int = 5,
        mode: Mode = "hybrid",
        depth: int = 100,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
        rerank_depth: int = 20,
    ) -> list[Hit]:
        """Top `k` documents. With a `reranker`, the first `max(rerank_depth, k)` candidates
        of `mode` are re-ordered by the reranker, which reads each document's best chunk."""
        ranked = self.candidates(query, depth).ranked(mode, rrf_k)
        chunk_scores = dict(self.bm25.search(query, len(self.bm25)))
        if reranker is not None:
            head = [d for d, _ in ranked[: max(rerank_depth, k)]]
            text_of = {d: self._best_chunk(d, chunk_scores) for d in head}
            ranked = rerank(query, head, text_of, reranker, depth=len(head))
        return [
            Hit(doc_id=d, score=s, text=self._best_chunk(d, chunk_scores), meta=self.doc_meta[d])
            for d, s in ranked[:k]
        ]

    def _best_chunk(self, doc_id: str, chunk_scores: dict[str, float]) -> str:
        """The document's chunk with the highest BM25 score for the query."""
        chunks = [cid for cid, did in self.chunk_to_doc.items() if did == doc_id]
        best = max(chunks, key=lambda cid: chunk_scores.get(cid, 0.0))
        return self.chunk_text[best]

    # --- persistence --------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        """Write the BM25 index and chunk map as JSON. Vectors live in Qdrant's own folder
        when the client was opened with `QdrantClient(path=directory / "qdrant")`."""
        directory.mkdir(parents=True, exist_ok=True)
        state = {
            "embedder": self.embedder.name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "next_point": self._next_point,
            "chunk_to_doc": self.chunk_to_doc,
            "chunk_text": self.chunk_text,
            "doc_meta": self.doc_meta,
            "bm25": self.bm25.to_dict(),
        }
        (directory / "index.json").write_text(json.dumps(state), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> HybridIndex:
        state = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        if state["embedder"] != embedder.name:
            raise ValueError(
                f"index was built with {state['embedder']!r}, not {embedder.name!r}"
            )
        index = cls(
            embedder,
            client=QdrantClient(path=str(directory / "qdrant")),
            chunk_size=state["chunk_size"],
            chunk_overlap=state["chunk_overlap"],
        )
        index.chunk_to_doc = state["chunk_to_doc"]
        index.chunk_text = state["chunk_text"]
        index.doc_meta = state["doc_meta"]
        index._next_point = state["next_point"]
        index.bm25 = BM25Index.from_dict(state["bm25"])
        return index
