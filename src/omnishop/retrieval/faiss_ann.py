"""Faiss approximate nearest neighbor (Flat-IP, HNSW, IVF-PQ) index over normalized embeddings."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import faiss
import numpy as np


def _l2_normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


@dataclass
class FaissANNIndex:
    """Faiss ANN vector index with chunk-to-parent deduplication and exact memory accounting."""

    index: Any
    parents: np.ndarray
    index_type: str
    dimensions: int
    build_seconds: float
    memory_bytes: int
    params: dict[str, Any]

    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        parents: Sequence[str] | np.ndarray,
        *,
        index_type: str = "hnsw",
        hnsw_m: int = 32,
        ef_construction: int = 128,
        ef_search: int = 64,
        nlist: int = 512,
        pq_m: int = 64,
        pq_bits: int = 8,
        nprobe: int = 16,
        train_samples: int = 50_000,
        seed: int = 20261208,
    ) -> FaissANNIndex:
        t0 = perf_counter()
        mat = _l2_normalize_rows(vectors)
        n_rows, dim = mat.shape
        parents_arr = np.asarray(list(parents) if not isinstance(parents, np.ndarray) else parents)
        if len(parents_arr) != n_rows:
            raise ValueError(f"Row count mismatch: {len(parents_arr)} parents vs {n_rows} vectors")

        kind = index_type.lower()
        params: dict[str, Any] = {}
        if kind == "flat_ip":
            index = faiss.IndexFlatIP(dim)
            index.add(mat)
            params = {"metric": "IP"}
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(dim, int(hnsw_m), faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = int(ef_construction)
            index.hnsw.efSearch = int(ef_search)
            index.add(mat)
            params = {"M": int(hnsw_m), "efConstruction": int(ef_construction), "efSearch": int(ef_search)}
        elif kind == "ivf_pq":
            eff_nlist = max(1, min(int(nlist), max(1, n_rows // 39)))
            eff_pq_m = int(pq_m)
            while eff_pq_m > 1 and (dim % eff_pq_m != 0):
                eff_pq_m //= 2
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFPQ(quantizer, dim, eff_nlist, eff_pq_m, int(pq_bits), faiss.METRIC_INNER_PRODUCT)
            train_n = min(n_rows, max(eff_nlist * 64, int(train_samples)))
            if train_n < n_rows:
                rng = np.random.default_rng(seed)
                sample_idx = np.sort(rng.choice(n_rows, size=train_n, replace=False))
                train_mat = np.ascontiguousarray(mat[sample_idx], dtype=np.float32)
            else:
                train_mat = mat
            index.train(train_mat)
            index.add(mat)
            index.nprobe = min(int(nprobe), eff_nlist)
            params = {"nlist": eff_nlist, "pq_m": eff_pq_m, "nbits": int(pq_bits), "nprobe": index.nprobe}
        else:
            raise ValueError(f"Unsupported Faiss index_type: {index_type!r}")

        build_sec = perf_counter() - t0
        mem_bytes = int(faiss.serialize_index(index).nbytes)
        return cls(
            index=index,
            parents=parents_arr,
            index_type=kind,
            dimensions=dim,
            build_seconds=round(build_sec, 3),
            memory_bytes=mem_bytes,
            params=params,
        )

    def set_search_param(self, *, ef_search: int | None = None, nprobe: int | None = None) -> None:
        if self.index_type == "hnsw" and ef_search is not None:
            self.index.hnsw.efSearch = int(ef_search)
            self.params["efSearch"] = int(ef_search)
        elif self.index_type == "ivf_pq" and nprobe is not None:
            eff = min(int(nprobe), int(self.index.nlist))
            self.index.nprobe = eff
            self.params["nprobe"] = eff

    def search_product_ids(
        self,
        query_vector: Sequence[float] | np.ndarray,
        *,
        limit: int = 50,
        overfetch_factor: int = 4,
    ) -> list[str]:
        if limit < 1:
            raise ValueError("limit must be positive")
        q = _l2_normalize_rows(np.asarray(query_vector, dtype=np.float32))
        if q.shape[1] != self.dimensions:
            raise ValueError(f"Query vector dim {q.shape[1]} != index dim {self.dimensions}")
        k = min(len(self.parents), max(limit, int(limit * overfetch_factor)))
        _, indices = self.index.search(q, k)
        seen: set[str] = set()
        out: list[str] = []
        for idx in indices[0]:
            if idx < 0:
                continue
            asin = str(self.parents[int(idx)])
            if asin in seen:
                continue
            seen.add(asin)
            out.append(asin)
            if len(out) >= limit:
                break
        return out

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        np.save(directory / "parents.npy", self.parents, allow_pickle=False)
        meta = {
            "index_type": self.index_type,
            "dimensions": self.dimensions,
            "build_seconds": self.build_seconds,
            "memory_bytes": self.memory_bytes,
            "params": self.params,
        }
        (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> FaissANNIndex:
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        index = faiss.read_index(str(directory / "index.faiss"))
        parents = np.load(directory / "parents.npy", allow_pickle=False)
        return cls(
            index=index,
            parents=parents,
            index_type=meta["index_type"],
            dimensions=int(meta["dimensions"]),
            build_seconds=float(meta["build_seconds"]),
            memory_bytes=int(meta["memory_bytes"]),
            params=dict(meta.get("params") or {}),
        )
