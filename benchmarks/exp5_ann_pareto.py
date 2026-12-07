"""Experiment 5: Faiss ANN (HNSW / IVF-PQ) vs Exact Brute-Force Pareto benchmark over 419,717 vectors."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from omnishop.eval_kit.datasets import load_retrieval_dataset
from omnishop.eval_kit.metrics import latency_percentiles, mrr_at_k, ndcg_at_k, recall_at_k
from omnishop.retrieval.faiss_ann import FaissANNIndex
from omnishop.retrieval.index_assets import hybrid_layout
from omnishop.retrieval.mmap_vector_index import MMapVectorIndex


def run_benchmark(root: Path = Path(".")) -> dict[str, Any]:
    root = Path(root).resolve()
    layout = hybrid_layout(root)
    emb_root = layout["embedding_manifest"].parent
    mmap_idx = MMapVectorIndex(layout["mmap_manifest"], root=emb_root)
    queries = [q for q in load_retrieval_dataset(root) if q.query_vector is not None and q.positives]

    n_rows, dim = mmap_idx.vectors.shape
    raw_bytes = int(n_rows * dim * 4)

    # 1. Exact brute-force global search across all 419,717 chunks (all domains combined)
    mmap_idx.search_product_ids(queries[0].query_vector, source_domain=None, limit=50)
    exact_rankings: dict[str, list[str]] = {}
    exact_lats: list[float] = []
    exact_mrr: list[float] = []
    exact_ndcg: list[float] = []
    for q in queries:
        t0 = perf_counter()
        top = mmap_idx.search_product_ids(q.query_vector, source_domain=None, limit=50)
        exact_lats.append((perf_counter() - t0) * 1000.0)
        exact_rankings[q.query_id] = top
        exact_mrr.append(mrr_at_k(top, q.graded_relevance, 50))
        exact_ndcg.append(ndcg_at_k(top, q.graded_relevance, 5))

    rows: list[dict[str, Any]] = [
        {
            "name": "Exact MMap Brute-Force (global 419k)",
            "index_type": "exact_mmap",
            "params": {},
            "size_mb": round(raw_bytes / (1024 * 1024), 2),
            "compression_ratio": 1.0,
            "build_seconds": 0.0,
            "latency": latency_percentiles(exact_lats),
            "recall_at_50_vs_exact": 1.0,
            "global_mrr_at_50": round(float(np.mean(exact_mrr)), 4),
            "global_ndcg_at_5": round(float(np.mean(exact_ndcg)), 4),
        }
    ]

    # Materialize normalized float32 array once for building Faiss HNSW & IVF-PQ
    vectors = np.array(mmap_idx.vectors, dtype=np.float32)
    parents = mmap_idx.parents

    def _eval_ann(label: str, ann: FaissANNIndex) -> dict[str, Any]:
        ann.search_product_ids(queries[0].query_vector, limit=50)
        lats, rec_exact, mrrs, ndcgs = [], [], [], []
        for q in queries:
            t0 = perf_counter()
            got = ann.search_product_ids(q.query_vector, limit=50)
            lats.append((perf_counter() - t0) * 1000.0)
            gt_set = set(exact_rankings[q.query_id])
            rec_exact.append(len(gt_set.intersection(got)) / max(1, len(gt_set)))
            mrrs.append(mrr_at_k(got, q.graded_relevance, 50))
            ndcgs.append(ndcg_at_k(got, q.graded_relevance, 5))
        return {
            "name": label,
            "index_type": ann.index_type,
            "params": dict(ann.params),
            "size_mb": round(ann.memory_bytes / (1024 * 1024), 2),
            "compression_ratio": round(raw_bytes / max(1, ann.memory_bytes), 2),
            "build_seconds": ann.build_seconds,
            "latency": latency_percentiles(lats),
            "recall_at_50_vs_exact": round(float(np.mean(rec_exact)), 4),
            "global_mrr_at_50": round(float(np.mean(mrrs)), 4),
            "global_ndcg_at_5": round(float(np.mean(ndcgs)), 4),
        }

    # 2. HNSW sweep across efSearch
    hnsw = FaissANNIndex.build(vectors, parents, index_type="hnsw", hnsw_m=32, ef_construction=128, ef_search=32)
    for ef in (32, 64, 128):
        hnsw.set_search_param(ef_search=ef)
        rows.append(_eval_ann(f"Faiss HNSW (M=32, efSearch={ef})", hnsw))

    # 3. IVF-PQ compression sweep across nprobe
    ivfpq = FaissANNIndex.build(vectors, parents, index_type="ivf_pq", nlist=512, pq_m=64, pq_bits=8, nprobe=8)
    for np_val in (8, 16, 32, 64):
        ivfpq.set_search_param(nprobe=np_val)
        rows.append(_eval_ann(f"Faiss IVF-PQ (512x64, nprobe={np_val})", ivfpq))

    return {
        "schema": "omnishop-exp5-ann-pareto-v1",
        "rows_indexed": int(n_rows),
        "dimensions": int(dim),
        "queries": len(queries),
        "results": rows,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 实验 5：41.9 万商品向量全局检索算法帕累托对比（Exact vs Faiss HNSW / IVF-PQ）",
        "",
        f"- 向量规模：`{report['rows_indexed']}` 分块 × `{report['dimensions']}` 维（Qwen3-Embedding-0.6B）| 全局无域过滤评测查询：`{report['queries']}` 条",
        "",
        "| 检索索引配置 | 内存占用 (MB) | 压缩比 | 构建耗时 (s) | Warm P50 (ms) | Warm P95 (ms) | Recall@50 (对精确全扫) | 全局 MRR@50 | 全局 NDCG@5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        lat = r["latency"]
        lines.append(
            f"| {r['name']} | {r['size_mb']:.2f} | {r['compression_ratio']:.2f}x | {r['build_seconds']:.2f} | "
            f"{lat['p50_ms']:.2f} | {lat['p95_ms']:.2f} | {r['recall_at_50_vs_exact'] * 100:.1f}% | "
            f"{r['global_mrr_at_50']:.4f} | {r['global_ndcg_at_5']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    root = Path(".")
    res = run_benchmark(root)
    out_dir = root / "benchmarks/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp5_ann_pareto.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(res)
    (out_dir / "exp5_ann_pareto.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
