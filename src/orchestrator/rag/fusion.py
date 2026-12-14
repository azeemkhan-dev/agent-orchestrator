"""Reciprocal Rank Fusion (Cormack et al., 2009)."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked lists of ids. Each list contributes 1 / (k + rank), with ranks from 1.

    RRF uses only positions, so BM25 scores and cosine similarities never need to be
    put on the same scale.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
