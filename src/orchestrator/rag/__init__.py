"""Hybrid retrieval: BM25 + dense embeddings (Qdrant), fused with Reciprocal Rank Fusion.

The names below load on first use, so `orchestrator.rag.bm25` (used by long-term memory)
works on a core install without the `[rag]` extra that the Qdrant index needs.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from orchestrator.rag.bm25 import BM25Index
    from orchestrator.rag.embeddings import Embedder, HashEmbedder
    from orchestrator.rag.fusion import reciprocal_rank_fusion
    from orchestrator.rag.index import Document, Hit, HybridIndex

_EXPORTS = {
    "BM25Index": "bm25",
    "Document": "index",
    "Embedder": "embeddings",
    "HashEmbedder": "embeddings",
    "Hit": "index",
    "HybridIndex": "index",
    "reciprocal_rank_fusion": "fusion",
}

__all__ = [
    "BM25Index",
    "Document",
    "Embedder",
    "HashEmbedder",
    "Hit",
    "HybridIndex",
    "reciprocal_rank_fusion",
]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
