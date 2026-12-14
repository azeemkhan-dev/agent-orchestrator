"""Benchmark BM25 vs dense vs hybrid (RRF) retrieval on a BEIR dataset.

    python -I scripts/benchmark_beir.py --dataset data/beir/scifact

Each document is indexed as one unit, because BEIR's relevance judgments are per document.
Every system ranks the top `--depth` candidates from each retriever; hybrid fuses those deep
lists and only then cuts to k. Reported on all test queries, plus a secondary slice of
queries that contain an acronym or alphanumeric ID. Results are written as JSON and Markdown.

With --rerank-model, a cross-encoder also re-orders the top --rerank-depth of the dense and
hybrid rankings (rows "dense+rerank" and "hybrid+rerank"); the rest of each list keeps its
first-stage order, so recall@100 stays comparable. Scores are cached per query, so an
interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from orchestrator.rag.embeddings import CachedEmbedder, FastEmbedder
from orchestrator.rag.index import Document, HybridIndex
from orchestrator.rag.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from orchestrator.rag.rerank import CachedReranker, CrossEncoderReranker, rerank
from orchestrator.rag.text import ACRONYM_OR_ID, has_acronym_or_id

BASE_SYSTEMS = ("bm25", "dense", "hybrid")
RERANKED = ("dense", "hybrid")  # first stages the cross-encoder re-orders
METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr@10")
SLICE_MIN_QUERIES = 30


Qrels = dict[str, dict[str, int]]


def load_beir(path: Path, split: str) -> tuple[list[Document], dict[str, str], Qrels]:
    docs = []
    with (path / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            docs.append(Document(str(row["_id"]), f"{title}. {text}" if title else text))
    queries = {}
    with (path / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]
    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(score)
    return docs, queries, qrels


def score(ranked: list[str], relevant: dict[str, int]) -> dict[str, float]:
    return {
        "ndcg@10": ndcg_at_k(ranked, relevant, 10),
        "recall@10": recall_at_k(ranked, relevant, 10),
        "recall@100": recall_at_k(ranked, relevant, 100),
        "mrr@10": mrr_at_k(ranked, relevant, 10),
    }


def summarize(
    per_query: dict[str, dict[str, dict[str, float]]], qids: list[str], systems: list[str]
) -> dict[str, Any]:
    return {
        system: {m: statistics.fmean(per_query[q][system][m] for q in qids) for m in METRICS}
        for system in systems
    } if qids else {}


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else "not committed"
    except OSError:
        return "git unavailable"


def table(summary: dict[str, Any]) -> str:
    lines = ["| System | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for system, row in summary.items():
        lines.append(f"| {system} | " + " | ".join(f"{row[m]:.4f}" for m in METRICS) + " |")
    return "\n".join(lines)


def relative(summary: dict[str, Any], metric: str, system: str, base: str = "dense") -> str:
    old, new = summary[base][metric], summary[system][metric]
    change = (new - old) / old * 100 if old else float("nan")
    return f"{system} vs {base} on {metric}: {old:.4f} -> {new:.4f} ({change:+.1f}%)"


def comparisons(summary: dict[str, Any]) -> list[str]:
    return [relative(summary, metric, system)
            for system in summary if system not in ("bm25", "dense")
            for metric in ("recall@10", "ndcg@10")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--depth", type=int, default=100, help="candidates per retriever")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=16, help="lower = less memory")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for embedding")
    parser.add_argument("--rerank-model", default=None,
                        help="cross-encoder, e.g. Xenova/ms-marco-MiniLM-L-6-v2 (off if unset)")
    parser.add_argument("--rerank-depth", type=int, default=20,
                        help="candidates re-ordered by the cross-encoder")
    args = parser.parse_args()

    started = time.perf_counter()
    name = args.dataset.name
    docs, queries, qrels = load_beir(args.dataset, args.split)
    qids = sorted(q for q in qrels if q in queries)  # only judged queries
    print(f"{name}: {len(docs):,} documents, {len(qids)} judged {args.split} queries")

    def progress(done: int, total: int) -> None:
        print(f"  embedded {done:,}/{total:,} documents", flush=True)

    embedder = CachedEmbedder(
        FastEmbedder(args.model, batch_size=args.batch_size, threads=args.threads),
        args.cache_dir, on_progress=progress,
    )
    index = HybridIndex(embedder, chunk_size=None)  # one point per document
    t0 = time.perf_counter()
    index.add(docs)
    index_seconds = time.perf_counter() - t0
    print(f"indexed in {index_seconds:.1f}s (embedding cache {'hit' if embedder.hit else 'miss'})")

    reranker = None
    systems = list(BASE_SYSTEMS)
    if args.rerank_model:
        reranker = CachedReranker(
            CrossEncoderReranker(args.rerank_model, batch_size=args.batch_size,
                                 threads=args.threads),
            args.cache_dir,
        )
        systems += [f"{s}+rerank" for s in RERANKED]
    text_of = {doc.id: doc.text for doc in docs}

    query_vectors = embedder.embed_queries([queries[q] for q in qids])
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    rerank_started = time.perf_counter()
    for n, (qid, vector) in enumerate(zip(qids, query_vectors, strict=True), start=1):
        query = queries[qid]
        candidates = index.candidates(query, depth=args.depth, query_vector=vector)
        rankings = {
            system: [d for d, _ in candidates.ranked(system, args.rrf_k)]  # type: ignore[arg-type]
            for system in BASE_SYSTEMS
        }
        if reranker is not None:
            for system in RERANKED:
                reordered = rerank(query, rankings[system], text_of, reranker,
                                   depth=args.rerank_depth)
                rankings[f"{system}+rerank"] = [d for d, _ in reordered]
            if n % 10 == 0 or n == len(qids):
                print(f"  re-ranked {n}/{len(qids)} queries "
                      f"({reranker.scored:,} pairs scored, {reranker.cached:,} from cache, "
                      f"{time.perf_counter() - rerank_started:.0f}s)", flush=True)
        per_query[qid] = {system: score(rankings[system], qrels[qid]) for system in systems}

    slice_qids = [q for q in qids if has_acronym_or_id(queries[q])]
    overall = summarize(per_query, qids, systems)
    sliced = summarize(per_query, slice_qids, systems)
    runtime = time.perf_counter() - started

    result = {
        "dataset": f"BEIR/{name}", "split": args.split, "documents": len(docs),
        "queries": len(qids), "slice": {
            "definition": "queries matching ACRONYM_OR_ID", "regex": ACRONYM_OR_ID.pattern,
            "queries": len(slice_qids), "indicative_only": len(slice_qids) < SLICE_MIN_QUERIES,
        },
        "embedding_model": args.model, "candidate_depth": args.depth, "rrf_k": args.rrf_k,
        "rerank_model": args.rerank_model,
        "rerank_depth": args.rerank_depth if args.rerank_model else None,
        "bm25": {"k1": index.bm25.k1, "b": index.bm25.b},
        "overall": overall, "acronym_id_slice": sliced,
        "git_commit": git_commit(), "python": platform.python_version(),
        "machine": platform.processor() or platform.machine(),
        "index_seconds": round(index_seconds, 1), "runtime_seconds": round(runtime, 1),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    note = " (fewer than 30 queries: indicative only)" if result["slice"]["indicative_only"] else ""
    md = [
        f"# Retrieval benchmark: BEIR/{name} ({args.split})", "",
        f"- Documents: {len(docs):,}; judged queries: {len(qids)}",
        f"- Embedding model: `{args.model}`; BM25 k1={index.bm25.k1}, b={index.bm25.b}",
        f"- Hybrid = RRF (k={args.rrf_k}) over the top {args.depth} of each retriever",
        *([f"- +rerank = `{args.rerank_model}` cross-encoder re-orders the top "
           f"{args.rerank_depth}; the rest keep their first-stage order"]
          if args.rerank_model else []),
        f"- Commit: {result['git_commit']}; runtime {runtime:.0f}s", "",
        "## All queries", "", table(overall), "", *comparisons(overall), "",
    ]
    if sliced:
        md += [f"## Queries with an acronym or ID ({len(slice_qids)} queries{note})", "",
               table(sliced), "", *comparisons(sliced), ""]
    (args.out_dir / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
