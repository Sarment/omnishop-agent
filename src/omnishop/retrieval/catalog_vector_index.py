"""Exact cosine search over the resumable catalog embedding shards."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ShardInfo:
    path: Path
    rows: int
    dimensions: int


def build_manifest(root: Path, output: Path, *, model: str, model_sha256: str,
                   field_view: str, layout: str, dimensions: int) -> dict:
    shards = []
    for path in sorted(root.glob("*/*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            vectors = payload["vectors"]
            chunks = payload["chunks_jsonl"].tobytes().splitlines()
            if vectors.ndim != 2 or vectors.shape[1] != dimensions or vectors.dtype != np.float32:
                raise ValueError(f"Invalid vector matrix: {path}")
            if vectors.shape[0] != len(chunks):
                raise ValueError(f"Vector and metadata counts differ: {path}")
            for raw in chunks:
                row = json.loads(raw)
                if not row.get("parent_asin") or not row.get("document_id"):
                    raise ValueError(f"Missing catalog identity: {path}")
        shards.append({"path": str(path.relative_to(root)), "rows": int(vectors.shape[0]),
                       "dimensions": int(vectors.shape[1])})
    if not shards:
        raise ValueError(f"No vector shards under {root}")
    manifest = {
        "version": 1, "root": str(root), "model": model, "model_sha256": model_sha256,
        "field_view": field_view, "layout": layout, "dimensions": dimensions,
        "shards": shards, "rows": sum(row["rows"] for row in shards),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def normalize_query(query_vector, dimensions):
    query = np.asarray(query_vector)
    if query.shape != (dimensions,) or query.dtype.kind not in 'fiu':
        raise ValueError('Query vector must be a one-dimensional numeric vector')
    query = query.astype(np.float64)
    if not np.isfinite(query).all():
        raise ValueError("Query vector has the wrong dimension or contains non-finite values")
    scale = np.max(np.abs(query))
    if scale == 0:
        raise ValueError('Query vector must be nonzero')
    # Scaling first avoids overflow and underflow in the squared norm.
    query = query / scale
    return (query / np.linalg.norm(query)).astype(np.float32)


class CatalogVectorIndex:
    """Exact scan with bounded memory and product-level deduplication."""

    def __init__(self, manifest: Path | dict, *, root: Path | None = None):
        self.manifest = json.loads(manifest.read_text()) if isinstance(manifest, Path) else manifest
        self.root = root or Path(self.manifest["root"])
        self.dimensions = self.manifest["dimensions"]
        self.shards = [ShardInfo(self.root / row["path"], row["rows"], row["dimensions"])
                       for row in self.manifest["shards"]]
        if any(shard.dimensions != self.dimensions for shard in self.shards):
            raise ValueError("Shard dimension mismatch")

    def _rows(self, shard):
        with np.load(shard.path, allow_pickle=False) as payload:
            vectors = payload["vectors"]
            rows = [json.loads(raw) for raw in payload["chunks_jsonl"].tobytes().splitlines()]
        return vectors, rows

    def search_chunks(self, query_vector, *, limit=50, source_domain=None):
        if limit < 1:
            raise ValueError("limit must be positive")
        query = normalize_query(query_vector, self.dimensions)
        heap = []
        sequence = 0
        for shard in self.shards:
            if source_domain and shard.path.parent.name != source_domain:
                continue
            vectors, rows = self._rows(shard)
            scores = vectors @ query
            for row, score in zip(rows, scores, strict=True):
                if source_domain and row.get("source_domain") != source_domain:
                    continue
                item = (float(score), -sequence, row)
                sequence += 1
                if len(heap) < limit:
                    heapq.heappush(heap, item)
                elif item[:2] > heap[0][:2]:
                    heapq.heapreplace(heap, item)
        return [(row, score) for score, _, row in sorted(heap, key=lambda item: (-item[0], -item[1]))]

    def search_products(self, query_vector, *, limit=10, chunk_candidates=50, source_domain=None):
        chunks = self.search_chunks(query_vector, limit=chunk_candidates, source_domain=source_domain)
        products = {}
        for row, score in chunks:
            products.setdefault(row["parent_asin"], (row, score))
            if len(products) == limit:
                break
        return list(products.values())

    def search_product_chunks(self, query_vector, product_id, *, limit=3, source_domain=None):
        if limit < 1:
            raise ValueError('limit must be positive')
        query = normalize_query(query_vector, self.dimensions)
        hits = []
        for shard in self.shards:
            if source_domain and shard.path.parent.name != source_domain:
                continue
            vectors, rows = self._rows(shard)
            for position, row in enumerate(rows):
                if row['parent_asin'] == product_id and (not source_domain or row.get('source_domain') == source_domain):
                    hits.append((row, float(vectors[position] @ query)))
        hits.sort(key=lambda item: -item[1])
        return hits[:limit]

    def search_product_ids(self, query_vector, *, limit=50, source_domain=None):
        """Rank distinct products by their best matching chunk across the partition."""
        if limit < 1:
            raise ValueError("limit must be positive")
        query = normalize_query(query_vector, self.dimensions)
        best = {}
        for shard_number, shard in enumerate(self.shards):
            if source_domain and shard.path.parent.name != source_domain:
                continue
            vectors, rows = self._rows(shard)
            scores = vectors @ query
            for position, row in enumerate(rows):
                asin = row["parent_asin"]
                candidate = (-float(scores[position]), shard_number, position, asin)
                if asin not in best or candidate < best[asin]:
                    best[asin] = candidate
        return [asin for _, _, _, asin in heapq.nsmallest(limit, best.values())]
