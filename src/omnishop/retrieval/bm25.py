from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    yield value


class BM25Index:
    def __init__(self, documents: list[dict[str, Any]], k1: float = 1.2, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.term_frequencies = [Counter(tokenize(document["text"])) for document in documents]
        self.lengths = [sum(frequencies.values()) for frequencies in self.term_frequencies]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.document_frequency: Counter[str] = Counter()
        self.postings: dict[str, list[int]] = defaultdict(list)
        for index, frequencies in enumerate(self.term_frequencies):
            for term in frequencies:
                self.document_frequency[term] += 1
                self.postings[term].append(index)

    def search(self, query: str, limit: int = 10) -> list[tuple[dict[str, Any], float]]:
        scores: dict[int, float] = defaultdict(float)
        total_documents = len(self.documents)
        for term in set(tokenize(query)):
            frequency = self.document_frequency.get(term, 0)
            if frequency == 0:
                continue
            inverse_document_frequency = math.log(1 + (total_documents - frequency + 0.5) / (frequency + 0.5))
            for document_index in self.postings[term]:
                term_frequency = self.term_frequencies[document_index][term]
                length = self.lengths[document_index]
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * length / max(self.average_length, 1e-9)
                )
                scores[document_index] += inverse_document_frequency * (
                    term_frequency * (self.k1 + 1) / denominator
                )
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(self.documents[index], score) for index, score in ranked[:limit]]


def product_ranking(results: list[tuple[dict[str, Any], float]], limit: int) -> list[str]:
    products = []
    seen = set()
    for document, _ in results:
        product_id = document["parent_asin"]
        if product_id not in seen:
            seen.add(product_id)
            products.append(product_id)
        if len(products) >= limit:
            break
    return products


def reciprocal_rank(ranking: list[str], relevant: set[str], cutoff: int) -> float:
    for rank, product_id in enumerate(ranking[:cutoff], start=1):
        if product_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate(index: BM25Index, queries: list[dict[str, Any]], cutoff: int = 10) -> dict[str, Any]:
    rows = []
    for query in queries:
        ranking = product_ranking(index.search(query["query"], limit=cutoff * 2), cutoff)
        relevant = set(query["relevant_product_ids"])
        rows.append(
            {
                "query_id": query["query_id"],
                "task_type": query["task_type"],
                "category_slice": query["category_slice"],
                "label_status": query["label_status"],
                "evaluation_mode": query.get("evaluation_mode", "catalog_retrieval"),
                "popularity_slice": query.get("popularity_slice", "unknown"),
                "recall_at_10": len(relevant.intersection(ranking[:cutoff])) / len(relevant),
                "mrr_at_10": reciprocal_rank(ranking, relevant, cutoff),
            }
        )

    def summarize(selected: list[dict[str, Any]]) -> dict[str, float | int]:
        if not selected:
            return {"queries": 0, "recall_at_10": 0.0, "mrr_at_10": 0.0}
        return {
            "queries": len(selected),
            "recall_at_10": sum(row["recall_at_10"] for row in selected) / len(selected),
            "mrr_at_10": sum(row["mrr_at_10"] for row in selected) / len(selected),
        }

    strong = [row for row in rows if row["label_status"] == "strong"]
    catalog_strong = [row for row in strong if row["evaluation_mode"] == "catalog_retrieval"]
    tool_required = [row for row in strong if row["evaluation_mode"] == "tool_required"]
    groups = {
        "strong_catalog_overall": summarize(catalog_strong),
        "strong_tool_required_negative_control": summarize(tool_required),
    }
    for field in ("task_type", "category_slice", "popularity_slice"):
        for value in sorted({row[field] for row in catalog_strong}):
            groups[f"strong_catalog_{field}:{value}"] = summarize(
                [row for row in catalog_strong if row[field] == value]
            )
    groups["weak_recommendation_seed"] = summarize(
        [row for row in rows if row["label_status"] == "weak_seed_positive"]
    )
    return {"model": "bm25", "cutoff": cutoff, "metrics": groups, "per_query": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the dependency-free BM25 retrieval baseline.")
    parser.add_argument("--documents", type=Path, default=Path("data/processed/pilot/catalog_documents.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("data/eval/seed_queries.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("work/experiments/bm25.json"))
    args = parser.parse_args()
    documents = list(iter_jsonl(args.documents))
    queries = list(iter_jsonl(args.queries))
    report = evaluate(BM25Index(documents), queries)
    report["documents"] = len(documents)
    report["queries"] = len(queries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()

