"""Experiment 1: Reproducible zero-API-cost storage & retrieval benchmarks.

Part 1A: Order storage (Linear JSONL scan vs SQLite OrderIndex vs Lazy memory offset)
         over 60,969 simulated orders (100 stratified get_order/details + 30 search_orders).
Part 1B: Catalog structured prefilter pushdown (post-filter vs CatalogMetadataIndex prefilter)
         across 24 structured-filter queries spanning 6 major domains (335,169 products total).
Part 1C: Hybrid retrieval ablation (BM25 vs Dense vs RRF equal vs RRF bm25=0.5)
         on 20 held-out queries across 12 domains using precomputed Qwen3-Embedding-0.6B vectors.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import time
from zoneinfo import ZoneInfo

import numpy as np

from omnishop.agent.tools import AccessContext, Catalog, Orders, catalog_constraint_evidence
from omnishop.data.catalog_review_overrides import load_domain_exclusions
from omnishop.pricing import catalog_price_minor
from omnishop.retrieval.bm25 import iter_jsonl
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex
from omnishop.retrieval.catalog_metadata_index import CatalogMetadataIndex
from omnishop.retrieval.catalog_retrieval_benchmark import load_cases
from omnishop.retrieval.hybrid import reciprocal_rank_fusion
from omnishop.retrieval.index_assets import hybrid_layout
from omnishop.retrieval.mmap_vector_index import MMapVectorIndex
from omnishop.retrieval.order_index import OrderIndex
from omnishop.retrieval.persistent_bm25 import PersistentBM25

ROOT = Path(__file__).resolve().parents[1]
ORDERS_PATH = ROOT / "data/processed/commerce_history_v1/orders.jsonl"
ORDER_SQLITE = ROOT / "work/indexes/orders_v1.sqlite"
PRODUCTS_DIR = ROOT / "data/processed/scale_100x_v1_2_1/products"
OVERRIDES_PATH = ROOT / "configs/catalog_review_overrides_v2.json"
ASIN_SQLITE = ROOT / "work/indexes/catalog_asin_v1.sqlite"
METADATA_SQLITE = ROOT / "work/indexes/catalog_metadata_v1.sqlite"

REFERENCE_AT = datetime(2026, 12, 1, tzinfo=timezone.utc)
TZ = ZoneInfo("UTC")


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize_ms(samples_ms: list[float]) -> dict[str, float | int]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "n": len(samples_ms),
        "min_ms": round(float(np.min(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(mean_ms, 4),
        "qps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _linear_get_order(orders_path: Path, user_id: str, order_id: str) -> dict | None:
    with orders_path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("order_id") == order_id and row.get("user_id") == user_id:
                return row
    return None


def _linear_search_orders(orders_path: Path, user_id: str) -> list[dict]:
    matches = []
    with orders_path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("user_id") == user_id:
                matches.append(row)
    return matches


def run_part_1a() -> dict:
    """Part 1A: Order lookup & user order history latency across 60,969 orders."""
    all_keys: list[tuple[str, str]] = []
    seen_users: list[str] = []
    seen_user_set: set[str] = set()
    with ORDERS_PATH.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            uid, oid = row["user_id"], row["order_id"]
            all_keys.append((uid, oid))
            if uid not in seen_user_set:
                seen_user_set.add(uid)
                seen_users.append(uid)

    total_orders = len(all_keys)
    step_get = max(1, total_orders // 100)
    get_targets = [all_keys[i * total_orders // 100] for i in range(100)]
    search_targets = [seen_users[i * len(seen_users) // 30] for i in range(30)]

    order_sha = _file_sha256(ORDERS_PATH)
    sqlite_orders = Orders(ORDERS_PATH, index=OrderIndex(ORDER_SQLITE, order_sha))
    lazy_orders = Orders(ORDERS_PATH, index=None)

    # Warm-up 1 call on SQLite, and measure cold build separately for lazy memory index.
    warm_ctx = AccessContext(get_targets[0][0], REFERENCE_AT, TZ, allow_order_reads=True)
    sqlite_orders.details(warm_ctx, get_targets[0][1])

    t0 = time.perf_counter()
    lazy_orders._ensure_memory_index()
    lazy_cold_build_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    linear_get_ms, sqlite_get_ms, lazy_get_ms = [], [], []
    for uid, oid in get_targets:
        ctx = AccessContext(uid, REFERENCE_AT, TZ, allow_order_reads=True)

        t0 = time.perf_counter()
        raw = _linear_get_order(ORDERS_PATH, uid, oid)
        linear_get_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        sq = sqlite_orders.details(ctx, oid)
        sqlite_get_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        lz = lazy_orders.details(ctx, oid)
        lazy_get_ms.append((time.perf_counter() - t0) * 1000.0)

        assert raw is not None and sq is not None and lz is not None
        assert sq["order_id"] == raw["order_id"] == lz["order_id"]
        assert sq["recorded_status"] == raw["status"] == lz["recorded_status"]
        assert len(sq["lines"]) == len(raw["lines"]) == len(lz["lines"])

    linear_search_ms, sqlite_search_ms, lazy_search_ms = [], [], []
    for uid in search_targets:
        ctx = AccessContext(uid, REFERENCE_AT, TZ, allow_order_reads=True)

        t0 = time.perf_counter()
        raw_list = _linear_search_orders(ORDERS_PATH, uid)
        linear_search_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        sq_list = sqlite_orders.search_orders(ctx)
        sqlite_search_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        lz_list = lazy_orders.search_orders(ctx)
        lazy_search_ms.append((time.perf_counter() - t0) * 1000.0)

        assert {r["order_id"] for r in sq_list} == {r["order_id"] for r in lz_list}
        assert len(sq_list) <= len(raw_list)

    lin_get_s = _summarize_ms(linear_get_ms)
    sq_get_s = _summarize_ms(sqlite_get_ms)
    lz_get_s = _summarize_ms(lazy_get_ms)

    lin_search_s = _summarize_ms(linear_search_ms)
    sq_search_s = _summarize_ms(sqlite_search_ms)
    lz_search_s = _summarize_ms(lazy_search_ms)

    return {
        "total_orders": total_orders,
        "total_users": len(seen_users),
        "single_order_lookup": {
            "linear_jsonl_scan": lin_get_s,
            "sqlite_order_index": sq_get_s,
            "lazy_memory_offset_warm": lz_get_s,
            "lazy_memory_cold_build_ms": lazy_cold_build_ms,
            "sqlite_speedup_vs_linear": {
                "p50": round(float(lin_get_s["p50_ms"]) / float(sq_get_s["p50_ms"]), 1),
                "p95": round(float(lin_get_s["p95_ms"]) / float(sq_get_s["p95_ms"]), 1),
                "mean": round(float(lin_get_s["mean_ms"]) / float(sq_get_s["mean_ms"]), 1),
            },
        },
        "user_order_history": {
            "linear_jsonl_scan": lin_search_s,
            "sqlite_order_index": sq_search_s,
            "lazy_memory_offset_warm": lz_search_s,
            "sqlite_speedup_vs_linear": {
                "p50": round(float(lin_search_s["p50_ms"]) / float(sq_search_s["p50_ms"]), 1),
                "p95": round(float(lin_search_s["p95_ms"]) / float(sq_search_s["p95_ms"]), 1),
                "mean": round(float(lin_search_s["mean_ms"]) / float(sq_search_s["mean_ms"]), 1),
            },
        },
    }


def _part_1b_queries() -> list[dict]:
    """24 deterministic structured-filter queries across 6 major catalog domains."""
    return [
        # Budget-only tight filters (8 queries)
        {"id": "b1", "group": "budget_only", "domain": "Electronics", "query": "protective airpod silicone case", "budget_minor": 1000, "budget_inclusive": True},
        {"id": "b2", "group": "budget_only", "domain": "Electronics", "query": "replacement tv remote control", "budget_minor": 800, "budget_inclusive": True},
        {"id": "b3", "group": "budget_only", "domain": "Home_and_Kitchen", "query": "ceramic coffee mug", "budget_minor": 1200, "budget_inclusive": True},
        {"id": "b4", "group": "budget_only", "domain": "Home_and_Kitchen", "query": "wall art poster print", "budget_minor": 1300, "budget_inclusive": True},
        {"id": "b5", "group": "budget_only", "domain": "Sports_and_Outdoors", "query": "outdoor vinyl sticker decal", "budget_minor": 600, "budget_inclusive": True},
        {"id": "b6", "group": "budget_only", "domain": "Office_Products", "query": "non-slip rubber mouse pad", "budget_minor": 1000, "budget_inclusive": True},
        {"id": "b7", "group": "budget_only", "domain": "Cell_Phones_and_Accessories", "query": "tempered glass screen protector", "budget_minor": 800, "budget_inclusive": True},
        {"id": "b8", "group": "budget_only", "domain": "Pet_Supplies", "query": "adjustable dog collar buckle", "budget_minor": 1000, "budget_inclusive": True},
        # Category-only filters (8 queries)
        {"id": "c1", "group": "category_only", "domain": "Electronics", "query": "protective tablet sleeve cover", "category": "Cases"},
        {"id": "c2", "group": "category_only", "domain": "Electronics", "query": "universal smart tv controller", "category": "Remote Controls"},
        {"id": "c3", "group": "category_only", "domain": "Home_and_Kitchen", "query": "funny heat changing tea cup", "category": "Coffee Mugs"},
        {"id": "c4", "group": "category_only", "domain": "Sports_and_Outdoors", "query": "college basketball fan shirt", "category": "T-Shirts"},
        {"id": "c5", "group": "category_only", "domain": "Office_Products", "query": "clear id card lanyard holder", "category": "Badge Holders"},
        {"id": "c6", "group": "category_only", "domain": "Cell_Phones_and_Accessories", "query": "silicone phone bumper cover", "category": "Basic Cases"},
        {"id": "c7", "group": "category_only", "domain": "Pet_Supplies", "query": "interactive rubber dog toy", "category": "Chew Toys"},
        {"id": "c8", "group": "category_only", "domain": "Office_Products", "query": "ergonomic desk mouse pad", "category": "Mouse Pads"},
        # Combined category + tight budget filters (8 queries)
        {"id": "cb1", "group": "category_and_budget", "domain": "Electronics", "query": "silicone protective cover", "category": "Cases", "budget_minor": 1000, "budget_inclusive": True},
        {"id": "cb2", "group": "category_and_budget", "domain": "Electronics", "query": "replacement tv remote", "category": "Remote Controls", "budget_minor": 900, "budget_inclusive": True},
        {"id": "cb3", "group": "category_and_budget", "domain": "Home_and_Kitchen", "query": "ceramic gift cup", "category": "Coffee Mugs", "budget_minor": 1500, "budget_inclusive": True},
        {"id": "cb4", "group": "category_and_budget", "domain": "Home_and_Kitchen", "query": "framed wall print decor", "category": "Posters & Prints", "budget_minor": 1400, "budget_inclusive": True},
        {"id": "cb5", "group": "category_and_budget", "domain": "Office_Products", "query": "retractable name badge reel", "category": "Badge Holders", "budget_minor": 800, "budget_inclusive": True},
        {"id": "cb6", "group": "category_and_budget", "domain": "Cell_Phones_and_Accessories", "query": "matte screen film protector", "category": "Screen Protectors", "budget_minor": 800, "budget_inclusive": True},
        {"id": "cb7", "group": "category_and_budget", "domain": "Pet_Supplies", "query": "quick release nylon collar", "category": "Basic Collars", "budget_minor": 1000, "budget_inclusive": True},
        {"id": "cb8", "group": "category_and_budget", "domain": "Sports_and_Outdoors", "query": "college team graphic shirt", "category": "T-Shirts", "budget_minor": 2000, "budget_inclusive": True},
    ]


def _check_card_compliance(card: dict, raw_product: dict, spec: dict, exclusions: dict[str, str]) -> bool:
    if catalog_constraint_evidence(
        raw_product,
        spec["domain"],
        exclusions,
        category=spec.get("category"),
        budget_minor=spec.get("budget_minor"),
        budget_inclusive=spec.get("budget_inclusive", False),
    ) is None:
        return False
    if spec.get("budget_minor") is not None:
        minor = catalog_price_minor(card.get("price"))
        if minor is None or card.get("currency") != "USD":
            return False
        limit = spec["budget_minor"]
        if not (minor <= limit if spec.get("budget_inclusive", False) else minor < limit):
            return False
    return True


def run_part_1b(bm25: PersistentBM25, catalog_paths: list[Path], domain_hashes: dict[str, str]) -> dict:
    """Part 1B: Structured filter pushdown (CatalogMetadataIndex prefilter vs postfilter)."""
    exclusions = load_domain_exclusions(OVERRIDES_PATH)
    asin_index = CatalogAsinIndex(ASIN_SQLITE, domain_hashes)
    metadata_index = CatalogMetadataIndex(METADATA_SQLITE, domain_hashes)

    catalog_postfilter = Catalog(
        catalog_paths, exclusions, bm25_index=bm25, asin_index=asin_index, metadata_index=None,
    )
    catalog_prefilter = Catalog(
        catalog_paths, exclusions, bm25_index=bm25, asin_index=asin_index, metadata_index=metadata_index,
    )

    queries = _part_1b_queries()
    # Warm up BM25 postings for the 6 target domains before timing.
    for dom in sorted({q["domain"] for q in queries}):
        catalog_prefilter.search_catalog("warm up", dom, limit=1)

    limit = 3
    results = {}
    for arm_name, catalog in (("postfilter_only", catalog_postfilter), ("metadata_prefilter", catalog_prefilter)):
        latencies_ms = []
        by_group_lat: dict[str, list[float]] = {}
        full_fills = 0
        non_empty = 0
        total_items = 0
        violations = 0
        per_query = []

        for q in queries:
            t0 = time.perf_counter()
            cards = catalog.search_catalog(
                q["query"],
                q["domain"],
                category=q.get("category"),
                budget_minor=q.get("budget_minor"),
                budget_inclusive=q.get("budget_inclusive", False),
                limit=limit,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            by_group_lat.setdefault(q["group"], []).append(elapsed_ms)

            raw_map = catalog.get_products([c["product_id"] for c in cards], (q["domain"],))
            for card in cards:
                raw_prod = raw_map.get(card["product_id"])
                if raw_prod is None or not _check_card_compliance(card, raw_prod, q, exclusions):
                    violations += 1

            count = len(cards)
            total_items += count
            if count == limit:
                full_fills += 1
            if count > 0:
                non_empty += 1
            per_query.append({"id": q["id"], "group": q["group"], "returned": count, "ms": round(elapsed_ms, 2)})

        results[arm_name] = {
            "queries": len(queries),
            "limit": limit,
            "latency": _summarize_ms(latencies_ms),
            "by_group_p50_ms": {grp: round(float(np.percentile(vals, 50)), 2) for grp, vals in by_group_lat.items()},
            "full_fill_rate": round(full_fills / len(queries), 4),
            "full_fills": full_fills,
            "non_empty_rate": round(non_empty / len(queries), 4),
            "non_empty_queries": non_empty,
            "total_returned_items": total_items,
            "constraint_violation_count": violations,
            "per_query": per_query,
        }

    return {
        "catalog_domains": len(catalog_paths),
        "queries_tested": len(queries),
        "arms": results,
    }


def _ir_metrics(ranking: list[str], positives: set[str], k_list=(3, 5, 50)) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in k_list:
        top = ranking[:k]
        hits = [rank for rank, asin in enumerate(top, 1) if asin in positives]
        out[f"hit_at_{k}"] = 1.0 if hits else 0.0
        out[f"recall_at_{k}"] = len(hits) / len(positives) if positives else 0.0
        out[f"mrr_at_{k}"] = (1.0 / hits[0]) if hits else 0.0
    # NDCG@5 with binary relevance
    dcg = sum(1.0 / math.log2(rank + 1) for rank, asin in enumerate(ranking[:5], 1) if asin in positives)
    ideal_len = min(5, len(positives))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_len + 1))
    out["ndcg_at_5"] = (dcg / idcg) if idcg > 0 else 0.0
    return out


def run_part_1c(bm25: PersistentBM25, vector_index: MMapVectorIndex) -> dict:
    """Part 1C: Hybrid retrieval ablation on 20 held-out queries across 12 domains."""
    cases = list(load_cases())
    top_k = 50
    rank_constant = 60

    # 1 untimed warmup pass to load domain BM25 postings and fault in mmap vector pages.
    for query, domain, vector in cases:
        bm25.search_product_ids(query["text"], domain=domain, limit=1)
        vector_index.search_product_ids(vector, source_domain=domain, limit=1)

    strategy_names = ("bm25_only", "dense_only", "rrf_equal_prod", "rrf_bm25_05")
    latencies: dict[str, list[float]] = {name: [] for name in strategy_names}
    per_query_scores: dict[str, dict[str, dict[str, float]]] = {name: {} for name in strategy_names}

    for pass_idx in range(3):
        for query, domain, vector in cases:
            qid = query["id"]
            positives = set(query["positive"])

            t0 = time.perf_counter()
            lexical = bm25.search_product_ids(query["text"], domain=domain, limit=top_k)
            lexical_ms = (time.perf_counter() - t0) * 1000.0
            latencies["bm25_only"].append(lexical_ms)

            t0 = time.perf_counter()
            dense = vector_index.search_product_ids(vector, source_domain=domain, limit=top_k)
            dense_ms = (time.perf_counter() - t0) * 1000.0
            latencies["dense_only"].append(dense_ms)

            t0 = time.perf_counter()
            rrf_eq = [asin for asin, _ in reciprocal_rank_fusion(lexical, dense, weights=(1.0, 1.0), rank_constant=rank_constant)]
            rrf_eq_fuse_ms = (time.perf_counter() - t0) * 1000.0
            latencies["rrf_equal_prod"].append(lexical_ms + dense_ms + rrf_eq_fuse_ms)

            t0 = time.perf_counter()
            rrf_05 = [asin for asin, _ in reciprocal_rank_fusion(lexical, dense, weights=(0.5, 1.0), rank_constant=rank_constant)]
            rrf_05_fuse_ms = (time.perf_counter() - t0) * 1000.0
            latencies["rrf_bm25_05"].append(lexical_ms + dense_ms + rrf_05_fuse_ms)

            if pass_idx == 0:
                per_query_scores["bm25_only"][qid] = _ir_metrics(lexical, positives)
                per_query_scores["dense_only"][qid] = _ir_metrics(dense, positives)
                per_query_scores["rrf_equal_prod"][qid] = _ir_metrics(rrf_eq, positives)
                per_query_scores["rrf_bm25_05"][qid] = _ir_metrics(rrf_05, positives)

    summary = {}
    metric_keys = ("hit_at_3", "recall_at_3", "hit_at_5", "recall_at_5", "recall_at_50", "mrr_at_5", "mrr_at_50", "ndcg_at_5")
    for name in strategy_names:
        rows = list(per_query_scores[name].values())
        agg = {k: round(mean(r[k] for r in rows), 4) for k in metric_keys}
        agg["latency"] = _summarize_ms(latencies[name])
        summary[name] = agg

    return {
        "queries": len(cases),
        "domains": sorted({domain for _, domain, _ in cases}),
        "indexed_chunks": int(vector_index.manifest["rows"]),
        "top_k": top_k,
        "rank_constant": rank_constant,
        "scope_note": "Warm index search and RRF fusion with cached Qwen3-Embedding-0.6B query vectors and oracle source domain; excludes LLM and query encoding latency.",
        "strategies": summary,
    }


def _render_markdown(report: dict) -> str:
    p1a = report["part_1a_orders"]
    p1b = report["part_1b_catalog_prefilter"]
    p1c = report["part_1c_hybrid_retrieval"]

    lines = [
        "# 实验 1：存储索引与混合检索性能基准报告",
        "",
        f"- 运行时间：`{report['generated_at']}`",
        "",
        "## 1A. 订单存储与查询延迟（60,969 条历史订单）",
        "",
        "| 查询类型 | 实现方式 | N | P50 (ms) | P95 (ms) | Mean (ms) | QPS | 相对线性扫描 P50 加速比 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    g = p1a["single_order_lookup"]
    lines.append(f"| 单笔订单详情 | 原始全量 JSONL 线性扫描 | {g['linear_jsonl_scan']['n']} | {g['linear_jsonl_scan']['p50_ms']:.3f} | {g['linear_jsonl_scan']['p95_ms']:.3f} | {g['linear_jsonl_scan']['mean_ms']:.3f} | {g['linear_jsonl_scan']['qps']} | 1.0x |")
    lines.append(f"| 单笔订单详情 | SQLite `OrderIndex`（字节偏移索引） | {g['sqlite_order_index']['n']} | {g['sqlite_order_index']['p50_ms']:.3f} | {g['sqlite_order_index']['p95_ms']:.3f} | {g['sqlite_order_index']['mean_ms']:.3f} | {g['sqlite_order_index']['qps']} | **{g['sqlite_speedup_vs_linear']['p50']}x** |")
    lines.append(f"| 单笔订单详情 | 惰性内存偏移索引（热查询，冷构建 {g['lazy_memory_cold_build_ms']} ms） | {g['lazy_memory_offset_warm']['n']} | {g['lazy_memory_offset_warm']['p50_ms']:.3f} | {g['lazy_memory_offset_warm']['p95_ms']:.3f} | {g['lazy_memory_offset_warm']['mean_ms']:.3f} | {g['lazy_memory_offset_warm']['qps']} | {round(g['linear_jsonl_scan']['p50_ms'] / g['lazy_memory_offset_warm']['p50_ms'], 1)}x |")

    s = p1a["user_order_history"]
    lines.append(f"| 用户订单列表 | 原始全量 JSONL 线性扫描 | {s['linear_jsonl_scan']['n']} | {s['linear_jsonl_scan']['p50_ms']:.3f} | {s['linear_jsonl_scan']['p95_ms']:.3f} | {s['linear_jsonl_scan']['mean_ms']:.3f} | {s['linear_jsonl_scan']['qps']} | 1.0x |")
    lines.append(f"| 用户订单列表 | SQLite `OrderIndex`（字节偏移索引） | {s['sqlite_order_index']['n']} | {s['sqlite_order_index']['p50_ms']:.3f} | {s['sqlite_order_index']['p95_ms']:.3f} | {s['sqlite_order_index']['mean_ms']:.3f} | {s['sqlite_order_index']['qps']} | **{s['sqlite_speedup_vs_linear']['p50']}x** |")
    lines.append(f"| 用户订单列表 | 惰性内存偏移索引（热查询） | {s['lazy_memory_offset_warm']['n']} | {s['lazy_memory_offset_warm']['p50_ms']:.3f} | {s['lazy_memory_offset_warm']['p95_ms']:.3f} | {s['lazy_memory_offset_warm']['mean_ms']:.3f} | {s['lazy_memory_offset_warm']['qps']} | {round(s['linear_jsonl_scan']['p50_ms'] / s['lazy_memory_offset_warm']['p50_ms'], 1)}x |")

    post = p1b["arms"]["postfilter_only"]
    pre = p1b["arms"]["metadata_prefilter"]
    lines.extend([
        "",
        "## 1B. 商品结构化条件预过滤下推（24 条跨 6 大类目约束查询，总库 335,169 商品）",
        "",
        "| 策略 | 查询数 | P50 (ms) | P95 (ms) | 满额返回率 (3/3) | 非空召回率 (>=1) | 返回合规商品总数 | 约束违规数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| 仅后置过滤 + 有界扩召回 | {post['queries']} | {post['latency']['p50_ms']:.2f} | {post['latency']['p95_ms']:.2f} | {post['full_fill_rate']*100:.1f}% ({post['full_fills']}/{post['queries']}) | {post['non_empty_rate']*100:.1f}% | {post['total_returned_items']} | {post['constraint_violation_count']} |",
        f"| `CatalogMetadataIndex` 预过滤下推 | {pre['queries']} | {pre['latency']['p50_ms']:.2f} | {pre['latency']['p95_ms']:.2f} | **{pre['full_fill_rate']*100:.1f}% ({pre['full_fills']}/{pre['queries']})** | **{pre['non_empty_rate']*100:.1f}%** | **{pre['total_returned_items']}** | {pre['constraint_violation_count']} |",
        "",
        "## 1C. 混合检索策略消融（20 条跨 12 类目 Held-Out 查询，419,717 个文本块）",
        "",
        f"> 口径说明：{p1c['scope_note']}",
        "",
        "| 检索策略 | Hit@3 | Hit@5 | Recall@5 | Recall@50 | MRR@5 | MRR@50 | NDCG@5 | Warm P50 (ms) | Warm P95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    labels_1c = {
        "bm25_only": "纯 BM25 (`PersistentBM25`)",
        "dense_only": "纯稠密向量 (`MMapVectorIndex`, Qwen3-0.6B)",
        "rrf_equal_prod": "混合 RRF 等权 (`weights=1.0:1.0, k=60`，当前线上)",
        "rrf_bm25_05": "混合 RRF 降词权 (`weights=0.5:1.0, k=60`)",
    }
    for key, label in labels_1c.items():
        st = p1c["strategies"][key]
        lines.append(
            f"| {label} | {st['hit_at_3']*100:.1f}% | {st['hit_at_5']*100:.1f}% | {st['recall_at_5']*100:.1f}% | "
            f"{st['recall_at_50']*100:.1f}% | {st['mrr_at_5']:.4f} | {st['mrr_at_50']:.4f} | {st['ndcg_at_5']:.4f} | "
            f"{st['latency']['p50_ms']:.3f} | {st['latency']['p95_ms']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks/results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    layout = hybrid_layout(ROOT)
    embedding_root = layout["embedding_manifest"].parent
    bm25 = PersistentBM25(layout["bm25_manifest"], root=embedding_root)
    vector_index = MMapVectorIndex(layout["mmap_manifest"], root=embedding_root)

    catalog_paths = sorted(PRODUCTS_DIR.glob("products_*.jsonl"))
    domain_hashes = {
        p.stem.removeprefix("products_"): _file_sha256(p)
        for p in catalog_paths
    }

    part_1a = run_part_1a()
    part_1b = run_part_1b(bm25, catalog_paths, domain_hashes)
    part_1c = run_part_1c(bm25, vector_index)

    report = {
        "schema": "omnishop-benchmark-exp1-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "part_1a_orders": part_1a,
        "part_1b_catalog_prefilter": part_1b,
        "part_1c_hybrid_retrieval": part_1c,
    }

    json_path = args.output_dir / "exp1_storage_retrieval.json"
    md_path = args.output_dir / "exp1_storage_retrieval.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
