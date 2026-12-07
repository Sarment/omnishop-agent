from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from omnishop.retrieval.bm25 import evaluate, iter_jsonl


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def embed_texts(model: Any, texts: Iterable[str], query: bool = False) -> np.ndarray:
    method = model.query_embed if query and hasattr(model, "query_embed") else model.embed
    return np.asarray(list(method(list(texts))), dtype=np.float32)


def load_model(model_name: str) -> Any:
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RuntimeError(
            "Dense retrieval requires FastEmbed. Install: python -m pip install -e '.[retrieval]'"
        ) from exc
    return TextEmbedding(model_name=model_name)


class DenseIndex:
    def __init__(self, documents: list[dict[str, Any]], embeddings: np.ndarray, model: Any):
        if len(documents) != len(embeddings):
            raise ValueError("Document and embedding counts differ")
        self.documents = documents
        self.embeddings = normalize_rows(embeddings)
        self.model = model

    def search(self, query: str, limit: int = 10) -> list[tuple[dict[str, Any], float]]:
        query_vector = normalize_rows(embed_texts(self.model, [query], query=True))[0]
        scores = self.embeddings @ query_vector
        limit = min(limit, len(scores))
        if limit == 0:
            return []
        candidates = np.argpartition(-scores, limit - 1)[:limit]
        ordered = candidates[np.argsort(-scores[candidates], kind="stable")]
        return [(self.documents[int(index)], float(scores[index])) for index in ordered]


def save_embeddings(path: Path, embeddings: np.ndarray, model_name: str, document_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        model_name=np.asarray([model_name]),
        document_ids=np.asarray(document_ids),
    )


def load_embeddings(path: Path, expected_document_ids: list[str], model_name: str) -> np.ndarray | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as payload:
        cached_model = str(payload["model_name"][0])
        cached_ids = payload["document_ids"].tolist()
        if cached_model != model_name or cached_ids != expected_document_ids:
            return None
        return np.asarray(payload["embeddings"], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local dense retrieval baseline.")
    parser.add_argument("--documents", type=Path, default=Path("data/processed/pilot/catalog_documents.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("data/eval/seed_queries.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("work/embeddings/all_minilm_l6_v2.npz"))
    parser.add_argument("--output", type=Path, default=Path("work/experiments/dense.json"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    documents = list(iter_jsonl(args.documents))
    queries = list(iter_jsonl(args.queries))
    document_ids = [document["document_id"] for document in documents]
    model = load_model(args.model)
    started = time.perf_counter()
    embeddings = load_embeddings(args.cache, document_ids, args.model)
    cache_hit = embeddings is not None
    if embeddings is None:
        embeddings = embed_texts(model, (document["text"] for document in documents))
        save_embeddings(args.cache, embeddings, args.model, document_ids)
    embedding_seconds = time.perf_counter() - started

    index = DenseIndex(documents, embeddings, model)
    started = time.perf_counter()
    report = evaluate(index, queries)
    query_seconds = time.perf_counter() - started
    report.update(
        {
            "model": "dense",
            "embedding_model": args.model,
            "documents": len(documents),
            "queries": len(queries),
            "cache_hit": cache_hit,
            "embedding_seconds": embedding_seconds,
            "query_seconds": query_seconds,
            "mean_query_seconds": query_seconds / len(queries) if queries else 0.0,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_query"}, indent=2))


if __name__ == "__main__":
    main()

