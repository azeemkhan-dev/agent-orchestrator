"""RAG core tests: hand-computed BM25/RRF/metrics plus an end-to-end hybrid search.
Uses the hash embedder and in-memory Qdrant, so no model downloads."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from orchestrator.rag import BM25Index, Document, HashEmbedder, HybridIndex
from orchestrator.rag.fusion import reciprocal_rank_fusion
from orchestrator.rag.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from orchestrator.rag.text import chunk_words, has_acronym_or_id, stem, tokenize

# --- text --------------------------------------------------------------------------------


def test_tokenizer_keeps_identifiers_whole_and_split() -> None:
    tokens = tokenize("Patch CVE-2021-44228 now; IL-6 and TP53 levels")
    assert "cve-2021-44228" in tokens and "44228" in tokens
    assert "il-6" in tokens and "il" in tokens and "6" in tokens
    assert "tp53" in tokens
    assert "and" not in tokens  # stopword


def test_stemmer_is_conservative() -> None:
    assert stem("cells") == "cell"
    assert stem("studies") == "study"
    assert stem("process") == "process"
    assert stem("tp53") == "tp53"


@pytest.mark.parametrize(
    ("query", "expected"),
    [("TP53 mutations cause cancer", True), ("IL-6 levels", True), ("HIV treatment", True),
     ("p53 is a tumor suppressor", True), ("Vitamin intake in 2010", False),
     ("Aspirin reduces risk of stroke", False)],
)
def test_acronym_or_id_slice(query: str, expected: bool) -> None:
    assert has_acronym_or_id(query) is expected


def test_chunking_overlaps() -> None:
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_words(words, size=10, overlap=2)
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert chunks[-1].split()[-1] == "w24"


# --- BM25 --------------------------------------------------------------------------------


def test_bm25_matches_a_hand_computed_score() -> None:
    index = BM25Index(k1=1.2, b=0.75)
    index.add(["a", "b"], ["kinase kinase pathway", "pathway signal"])
    (top, score), *_ = index.search("kinase", k=2)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))  # N=2, df=1
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / 2.5)  # doc length 3, average 2.5
    assert top == "a"
    assert score == pytest.approx(idf * 2 * 2.2 / (2 + norm))


def test_bm25_ranks_exact_identifier_first() -> None:
    index = BM25Index()
    index.add(
        ["x", "y", "z"],
        ["Log4Shell is tracked as CVE-2021-44228", "CVE-2021-45046 follow-up fix",
         "general notes about logging"],
    )
    assert index.search("CVE-2021-44228", k=1)[0][0] == "x"


def test_bm25_round_trips_through_json() -> None:
    index = BM25Index()
    index.add(["a", "b"], ["alpha beta", "beta gamma"])
    restored = BM25Index.from_dict(index.to_dict())
    assert restored.search("gamma") == index.search("gamma")


# --- fusion and metrics ------------------------------------------------------------------


def test_rrf_by_hand() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert max(fused, key=lambda d: fused[d]) == "b"


def test_metrics_by_hand() -> None:
    ranked = ["d1", "d2", "d3", "d4"]
    relevant = {"d2": 1, "d4": 1, "d9": 1}
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)
    assert mrr_at_k(ranked, relevant, 10) == pytest.approx(1 / 2)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, relevant, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["x"], {"x": 0}, 10) == 0.0


# --- hybrid index ------------------------------------------------------------------------

DOCS = [
    Document("cve", "Log4Shell (CVE-2021-44228) is a remote code execution bug in Log4j."),
    Document("sort", "Merge sort divides the list, sorts both halves and merges them."),
    Document("p53", "The TP53 gene encodes p53, a tumor suppressor protein."),
    Document("long", " ".join(["filler"] * 300) + " rare needle phrase " + " ".join(["x"] * 50)),
]


def make_index() -> HybridIndex:
    index = HybridIndex(HashEmbedder(), chunk_size=100, chunk_overlap=10)
    index.add(DOCS)
    return index


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_mode_finds_the_identifier_document(mode: str) -> None:
    hits = make_index().search("CVE-2021-44228", k=2, mode=mode)  # type: ignore[arg-type]
    assert hits[0].doc_id == "cve"


def test_chunks_collapse_to_documents_and_return_the_matching_chunk() -> None:
    index = make_index()
    hits = index.search("rare needle phrase", k=4)
    ids = [h.doc_id for h in hits]
    assert ids[0] == "long" and len(ids) == len(set(ids))
    assert "needle" in hits[0].text


def test_candidates_are_deep_and_hybrid_fuses_both() -> None:
    cands = make_index().candidates("tumor suppressor TP53", depth=10)
    assert cands.bm25[0] == "p53"
    assert {d for d, _ in cands.ranked("hybrid")} == set(cands.bm25) | set(cands.dense)


def test_duplicate_document_ids_are_rejected() -> None:
    index = make_index()
    with pytest.raises(ValueError):
        index.add([Document("cve", "again")])


def test_embedding_cache_resumes_after_interruption(tmp_path: Path) -> None:
    from orchestrator.rag.embeddings import CachedEmbedder

    class Flaky(HashEmbedder):
        def __init__(self, fail_after: int | None) -> None:
            super().__init__(dim=8)
            self.calls = 0
            self.fail_after = fail_after

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            if self.fail_after is not None and self.calls > self.fail_after:
                raise MemoryError("simulated out-of-memory")
            return super().embed_documents(texts)

    texts = [f"document number {i}" for i in range(10)]
    first = CachedEmbedder(Flaky(fail_after=2), tmp_path, shard_size=3)
    with pytest.raises(MemoryError):
        first.embed_documents(texts)  # dies on the third of four shards

    inner = Flaky(fail_after=None)
    second = CachedEmbedder(inner, tmp_path, shard_size=3)
    vectors = second.embed_documents(texts)
    assert inner.calls == 2  # only the two missing shards were embedded
    assert (second.cached_shards, second.embedded_shards) == (2, 2)
    assert vectors == HashEmbedder(dim=8).embed_documents(texts)
    assert CachedEmbedder(Flaky(fail_after=0), tmp_path, shard_size=3).embed_documents(texts)


async def test_ingest_folder_and_search_docs_tool(tmp_path: Path) -> None:
    from orchestrator.rag.ingest import build_index
    from orchestrator.tools import build_default_registry

    docs_dir = tmp_path / "docs"
    (docs_dir / "sec").mkdir(parents=True)
    (docs_dir / "sec" / "log4j.md").write_text(
        "# Advisory\nCVE-2021-44228 lets attackers run code via JNDI lookups.", encoding="utf-8"
    )
    (docs_dir / "sorting.txt").write_text("Merge sort is O(n log n).", encoding="utf-8")
    (docs_dir / "image.png").write_bytes(b"\x89PNG")  # unsupported: ignored
    skipped: list[str] = []
    build_index(docs_dir, tmp_path / "idx", HashEmbedder(),
                on_skip=lambda p, why: skipped.append(p.name))

    # Without an index the tool is not offered; with one it is.
    assert "search_docs" not in build_default_registry(tmp_path / "ws").names
    registry = build_default_registry(tmp_path / "ws", tmp_path / "idx", HashEmbedder)
    result = await registry.get("search_docs").fn({"query": "CVE-2021-44228"})
    assert result.startswith("[1] sec/log4j.md")
    assert skipped == []


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    index = HybridIndex(HashEmbedder(), client=client, chunk_size=100, chunk_overlap=10)
    index.add(DOCS)
    index.save(tmp_path)
    client.close()

    restored = HybridIndex.load(tmp_path, HashEmbedder())
    assert restored.search("merge sort halves", k=1)[0].doc_id == "sort"
    restored.client.close()


# --- re-ranking --------------------------------------------------------------------------


class Fixed:
    """Reranker with preset scores per text; records what it was asked to score."""

    name = "fixed"

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.seen: list[str] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.seen.extend(texts)
        return [self.scores[t] for t in texts]


def test_rerank_reorders_only_the_head_and_keeps_the_tail() -> None:
    from orchestrator.rag.rerank import rerank

    ranked = ["a", "b", "c", "d", "e"]
    text_of = {d: d.upper() for d in ranked}
    reranker = Fixed({"A": 0.1, "B": 0.9, "C": 0.5})
    result = rerank("q", ranked, text_of, reranker, depth=3)
    assert [d for d, _ in result] == ["b", "c", "a", "d", "e"]  # tail in original order
    assert reranker.seen == ["A", "B", "C"]  # only the head was scored
    scores = [s for _, s in result]
    assert scores == sorted(scores, reverse=True)


def test_rerank_ties_keep_first_stage_order() -> None:
    from orchestrator.rag.rerank import rerank

    result = rerank("q", ["x", "y", "z"], {"x": "X", "y": "Y", "z": "Z"},
                    Fixed({"X": 1.0, "Y": 2.0, "Z": 1.0}), depth=3)
    assert [d for d, _ in result] == ["y", "x", "z"]


def test_rerank_cache_scores_each_pair_once_and_resumes(tmp_path: Path) -> None:
    from orchestrator.rag.rerank import CachedReranker

    inner = Fixed({"A": 1.0, "B": 2.0, "C": 3.0})
    cached = CachedReranker(inner, tmp_path)
    assert cached.score("q", ["A", "B"]) == [1.0, 2.0]
    assert cached.score("q", ["B", "C"]) == [2.0, 3.0]  # B from cache, only C is new
    assert inner.seen == ["A", "B", "C"]
    assert (cached.scored, cached.cached) == (3, 1)

    fresh = Fixed({})  # a new process: everything must come from disk
    assert CachedReranker(fresh, tmp_path).score("q", ["C", "A"]) == [3.0, 1.0]
    assert fresh.seen == []
    assert not list(tmp_path.glob("*.tmp.json"))


def test_overlap_reranker_prefers_texts_with_the_query_terms() -> None:
    from orchestrator.rag.rerank import OverlapReranker

    scores = OverlapReranker().score("tumor suppressor", ["a tumor suppressor gene", "merge sort"])
    assert scores[0] > scores[1] == 0.0


def test_search_with_reranker_returns_reranked_hits() -> None:
    from orchestrator.rag.rerank import OverlapReranker

    index = make_index()
    hits = index.search("TP53 tumor suppressor protein", k=2, reranker=OverlapReranker())
    assert hits[0].doc_id == "p53"
    assert len(hits) == 2 and hits[0].score >= hits[1].score
    # k larger than rerank_depth still returns k hits
    assert len(index.search("gene", k=4, reranker=OverlapReranker(), rerank_depth=1)) == 4


async def test_search_docs_tool_uses_the_reranker(tmp_path: Path) -> None:
    from orchestrator.rag.ingest import build_index
    from orchestrator.rag.rerank import OverlapReranker
    from orchestrator.tools import build_default_registry, reranker_factory

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "p53.txt").write_text("TP53 encodes the p53 tumor suppressor.", encoding="utf-8")
    (docs_dir / "sort.txt").write_text("Merge sort is O(n log n).", encoding="utf-8")
    build_index(docs_dir, tmp_path / "idx", HashEmbedder())

    made: list[OverlapReranker] = []

    def factory() -> OverlapReranker:
        made.append(OverlapReranker())
        return made[-1]

    registry = build_default_registry(tmp_path / "ws", tmp_path / "idx", HashEmbedder, factory)
    result = await registry.get("search_docs").fn({"query": "tumor suppressor"})
    assert result.startswith("[1] p53.txt")
    assert len(made) == 1
    assert reranker_factory("") is None  # off by default: no model download
