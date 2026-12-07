from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from omnishop.retrieval.bm25 import BM25Index, evaluate, iter_jsonl
from omnishop.retrieval.dense import DEFAULT_MODEL, DenseIndex, embed_texts, load_embeddings, load_model


def reciprocal_rank_fusion(*rankings, rank_constant=60, weights=None):
    """Combine ordered ID lists using one nonnegative weight per channel."""
    weights = (1.0,) * len(rankings) if weights is None else tuple(weights)
    if (not math.isfinite(rank_constant) or rank_constant < 0 or len(weights) != len(rankings)
            or any(not math.isfinite(weight) or weight < 0 for weight in weights)):
        raise ValueError("Invalid RRF parameters")
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights, strict=True):
        if weight == 0:
            continue
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += weight / (rank_constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRRFIndex:
    def __init__(self, bm25: BM25Index, dense: DenseIndex, rank_constant: int = 60, candidate_k: int = 50):
        self.bm25 = bm25
        self.dense = dense
        self.rank_constant = rank_constant
        self.candidate_k = candidate_k

    def search(self, query: str, limit: int = 10) -> list[tuple[dict[str, Any], float]]:
        scores: dict[str, float] = defaultdict(float)
        documents: dict[str, dict[str, Any]] = {}
        for result_set in (
            self.bm25.search(query, self.candidate_k),
            self.dense.search(query, self.candidate_k),
        ):
            for rank, (document, _) in enumerate(result_set, start=1):
                document_id = document["document_id"]
                documents[document_id] = document
                scores[document_id] += 1.0 / (self.rank_constant + rank)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [(documents[document_id], score) for document_id, score in ranked]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BM25 + dense reciprocal-rank-fusion baseline.")
    parser.add_argument("--documents", type=Path, default=Path("data/processed/pilot/catalog_documents.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("data/eval/seed_queries.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("work/embeddings/all_minilm_l6_v2.npz"))
    parser.add_argument("--output", type=Path, default=Path("work/experiments/hybrid_rrf.json"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--rank-constant", type=int, default=60)
    parser.add_argument("--candidate-k", type=int, default=50)
    args = parser.parse_args()

    documents = list(iter_jsonl(args.documents))
    queries = list(iter_jsonl(args.queries))
    model = load_model(args.model)
    document_ids = [document["document_id"] for document in documents]
    embeddings = load_embeddings(args.cache, document_ids, args.model)
    if embeddings is None:
        embeddings = embed_texts(model, (document["text"] for document in documents))

    index = HybridRRFIndex(
        BM25Index(documents),
        DenseIndex(documents, embeddings, model),
        rank_constant=args.rank_constant,
        candidate_k=args.candidate_k,
    )
    started = time.perf_counter()
    report = evaluate(index, queries)
    query_seconds = time.perf_counter() - started
    report.update(
        {
            "model": "hybrid_rrf",
            "embedding_model": args.model,
            "documents": len(documents),
            "queries": len(queries),
            "rank_constant": args.rank_constant,
            "candidate_k": args.candidate_k,
            "query_seconds": query_seconds,
            "mean_query_seconds": query_seconds / len(queries) if queries else 0.0,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_query"}, indent=2))


if __name__ == "__main__":
    main()

