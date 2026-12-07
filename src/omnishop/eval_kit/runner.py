"""Async evaluation runner with JSONL incremental resume, cost circuit breaker, and RAG runner."""

from __future__ import annotations

import asyncio
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Awaitable, Callable

from omnishop.eval_kit.datasets import load_esci_jsonl, load_retrieval_dataset
from omnishop.eval_kit.metrics import (
    context_precision_at_k,
    cost_per_successful_task,
    hit_rate_at_k,
    latency_percentiles,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_diff_ci,
    pass_at_k,
    pass_pow_k,
    precision_at_k,
    recall_at_k,
)
from omnishop.eval_kit.schema import CaseRunRecord, EvalCase, RetrievalQuery
from omnishop.retrieval.bm25 import BM25Index
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex
from omnishop.retrieval.cross_encoder import load_default_reranker
from omnishop.retrieval.hybrid import reciprocal_rank_fusion
from omnishop.retrieval.index_assets import hybrid_layout
from omnishop.retrieval.mmap_vector_index import MMapVectorIndex
from omnishop.retrieval.persistent_bm25 import PersistentBM25
from omnishop.retrieval.query_rewrite import (
    DeterministicQueryNormalizer,
    _mentions_excluded_positively,
    multi_query_rrf_search,
)
from omnishop.runtime.artifacts import digest


def _product_rerank_text(row: dict[str, Any] | None, max_chars: int = 900) -> str:
    if not row:
        return ""
    title = str(row.get("title") or "").strip()
    attrs = " ".join(
        f"{a.get('canonical_name')}:{a.get('value_text')}"
        for a in (row.get("attributes") or [])[:12]
        if a.get("value_text")
    )
    feats = " ".join(str(f) for f in (row.get("features") or [])[:4])
    desc = " ".join(str(d) for d in (row.get("description") or [])[:1])
    text = f"{title} | {attrs} | {feats} | {desc}".strip()
    return text[:max_chars]


def evaluate_retrieval_queries(
    queries: list[RetrievalQuery],
    *,
    bm25: PersistentBM25,
    vector_index: MMapVectorIndex,
    top_k: int = 50,
    rank_constant: int = 60,
    warmup: bool = True,
    rerankers: dict[str, Any] | None = None,
    doc_text_lookup: Callable[[str, list[str]], dict[str, str]] | None = None,
    rerank_top_n: int = 25,
) -> dict[str, Any]:
    """Evaluate BM25, Dense, RRF, and two-stage Cross-Encoder reranking across all IR metrics."""
    valid_queries = [q for q in queries if q.domain and q.query_vector is not None and q.positives]
    active_rerankers = {k: v for k, v in (rerankers or {}).items() if v is not None and doc_text_lookup is not None}
    if warmup:
        for q in valid_queries:
            bm25.search_product_ids(q.text, domain=q.domain, limit=1)
            vector_index.search_product_ids(q.query_vector, source_domain=q.domain, limit=1)
        for rr in active_rerankers.values():
            rr.score_pairs([("warmup query", "warmup product title")], batch_size=1)

    strategies = ("bm25_only", "dense_only", "rrf_equal_1_1", "rrf_weighted_05_1", *active_rerankers.keys())
    latencies: dict[str, list[float]] = {s: [] for s in strategies}
    per_query_metrics: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}

    for q in valid_queries:
        t0 = perf_counter()
        lex = bm25.search_product_ids(q.text, domain=q.domain, limit=top_k)
        lex_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        den = vector_index.search_product_ids(q.query_vector, source_domain=q.domain, limit=top_k)
        den_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        rrf_eq = [asin for asin, _ in reciprocal_rank_fusion(lex, den, weights=(1.0, 1.0), rank_constant=rank_constant)]
        rrf_eq_ms = lex_ms + den_ms + (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        rrf_w = [asin for asin, _ in reciprocal_rank_fusion(lex, den, weights=(0.5, 1.0), rank_constant=rank_constant)]
        rrf_w_ms = lex_ms + den_ms + (perf_counter() - t0) * 1000.0

        rankings: dict[str, tuple[list[str], float]] = {
            "bm25_only": (lex, lex_ms),
            "dense_only": (den, den_ms),
            "rrf_equal_1_1": (rrf_eq, rrf_eq_ms),
            "rrf_weighted_05_1": (rrf_w, rrf_w_ms),
        }

        if active_rerankers:
            pool_ids = rrf_w[:rerank_top_n]
            tail_ids = rrf_w[rerank_top_n:]
            t_fetch = perf_counter()
            texts = doc_text_lookup(q.domain, pool_ids)
            fetch_ms = (perf_counter() - t_fetch) * 1000.0
            cand_pairs = [(pid, texts.get(pid) or pid) for pid in pool_ids]
            for r_name, rr_model in active_rerankers.items():
                t_rr = perf_counter()
                reranked = [pid for pid, _ in rr_model.rerank(q.text, cand_pairs)]
                rr_ms = (perf_counter() - t_rr) * 1000.0
                rankings[r_name] = (reranked + tail_ids, rrf_w_ms + fetch_ms + rr_ms)
        for s_name, (ranking, elapsed_ms) in rankings.items():
            latencies[s_name].append(elapsed_ms)
            per_query_metrics[s_name].append({
                "query_id": q.query_id,
                "split": q.split,
                "precision_at_3": precision_at_k(ranking, q.graded_relevance, 3),
                "precision_at_5": precision_at_k(ranking, q.graded_relevance, 5),
                "recall_at_3": recall_at_k(ranking, q.graded_relevance, 3),
                "recall_at_5": recall_at_k(ranking, q.graded_relevance, 5),
                "recall_at_50": recall_at_k(ranking, q.graded_relevance, 50),
                "hit_at_3": hit_rate_at_k(ranking, q.graded_relevance, 3),
                "hit_at_5": hit_rate_at_k(ranking, q.graded_relevance, 5),
                "mrr_at_5": mrr_at_k(ranking, q.graded_relevance, 5),
                "mrr_at_50": mrr_at_k(ranking, q.graded_relevance, 50),
                "ndcg_at_5": ndcg_at_k(ranking, q.graded_relevance, 5),
                "map_at_5": map_at_k(ranking, q.graded_relevance, 5),
                "context_precision_at_5": context_precision_at_k(ranking, q.graded_relevance, 5),
            })

    metric_names = (
        "precision_at_3",
        "precision_at_5",
        "recall_at_3",
        "recall_at_5",
        "recall_at_50",
        "hit_at_3",
        "hit_at_5",
        "mrr_at_5",
        "mrr_at_50",
        "ndcg_at_5",
        "map_at_5",
        "context_precision_at_5",
    )

    def _agg(rows: list[dict[str, Any]], lats: list[float]) -> dict[str, Any]:
        if not rows:
            return {"queries": 0}
        out: dict[str, Any] = {"queries": len(rows)}
        for m in metric_names:
            out[m] = round(mean(r[m] for r in rows), 4)
        out["latency"] = latency_percentiles(lats)
        return out

    splits: dict[str, Any] = {"all": {}, "dev": {}, "held_out": {}}
    for s_name in strategies:
        rows = per_query_metrics[s_name]
        splits["all"][s_name] = _agg(rows, latencies[s_name])
        for split_name in ("dev", "held_out"):
            sub_idx = [i for i, r in enumerate(rows) if r["split"] == split_name]
            splits[split_name][s_name] = _agg(
                [rows[i] for i in sub_idx],
                [latencies[s_name][i] for i in sub_idx],
            )
    significance: dict[str, Any] = {}
    if valid_queries:
        best_rr_name = next((n for n in ("rrf_rerank_mxbai", "rrf_rerank_minilm") if n in per_query_metrics), "rrf_equal_1_1")
        for base_name in ("bm25_only", "rrf_equal_1_1"):
            if base_name == best_rr_name:
                continue
            significance[f"{best_rr_name}_vs_{base_name}"] = {
                "mrr_at_50": paired_bootstrap_diff_ci(
                    [r["mrr_at_50"] for r in per_query_metrics[base_name]],
                    [r["mrr_at_50"] for r in per_query_metrics[best_rr_name]],
                ),
                "ndcg_at_5": paired_bootstrap_diff_ci(
                    [r["ndcg_at_5"] for r in per_query_metrics[base_name]],
                    [r["ndcg_at_5"] for r in per_query_metrics[best_rr_name]],
                ),
            }

    return {
        "queries_total": len(valid_queries),
        "splits": splits,
        "indexed_chunks": int(vector_index.manifest["rows"]),
        "significance": significance,
    }


def evaluate_retrieval_suite(root: Path) -> dict[str, Any]:
    """Load default 30-query RAG corpus + persistent indexes + ONNX rerankers and evaluate Layer 1."""
    root = Path(root)
    layout = hybrid_layout(root)
    emb_root = layout["embedding_manifest"].parent
    bm25 = PersistentBM25(layout["bm25_manifest"], root=emb_root)
    vector_index = MMapVectorIndex(layout["mmap_manifest"], root=emb_root)
    queries = load_retrieval_dataset(root)

    catalog_paths = sorted((root / "data/processed/scale_100x_v1_2_1/products").glob("products_*.jsonl"))
    domain_paths = {p.stem.removeprefix("products_"): p for p in catalog_paths}
    asin_db = root / "work/indexes/catalog_asin_v1.sqlite"
    doc_lookup = None
    if domain_paths and asin_db.is_file():
        asin_index = CatalogAsinIndex(asin_db, {d: digest(p) for d, p in domain_paths.items()})

        def doc_lookup(domain: str, asins: list[str]) -> dict[str, str]:
            path = domain_paths.get(domain)
            if path is None or not asins:
                return {}
            rows = asin_index.get(asins, {domain: path})
            return {pid: _product_rerank_text(rows.get(pid)) for pid in asins}

    rerankers = {
        "rrf_rerank_minilm": load_default_reranker("minilm"),
        "rrf_rerank_mxbai": load_default_reranker("mxbai"),
    }
    return evaluate_retrieval_queries(
        queries,
        bm25=bm25,
        vector_index=vector_index,
        rerankers=rerankers,
        doc_text_lookup=doc_lookup,
    )


class EvalRunner:
    """Async evaluation harness supporting concurrency, JSONL resume, and cost circuit breaker."""

    def __init__(
        self,
        *,
        concurrency: int = 4,
        max_cost_cny: float | None = None,
    ):
        self.concurrency = max(1, concurrency)
        self.max_cost_cny = max_cost_cny

    @staticmethod
    def load_existing(jsonl_path: Path | None) -> list[dict[str, Any]]:
        if jsonl_path is None or not jsonl_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    async def run(
        self,
        cases: list[EvalCase],
        execute_fn: Callable[[EvalCase, int], Awaitable[CaseRunRecord]],
        *,
        repeats: int = 1,
        output_jsonl: Path | None = None,
    ) -> dict[str, Any]:
        existing = self.load_existing(output_jsonl)
        done_keys = {(r["case_id"], int(r["repeat_idx"])) for r in existing}
        records: list[dict[str, Any]] = list(existing)
        cumulative_cost = sum(float(r.get("cost_cny") or 0.0) for r in existing)
        cost_stopped = False

        if output_jsonl is not None:
            output_jsonl.parent.mkdir(parents=True, exist_ok=True)

        sem = asyncio.Semaphore(self.concurrency)
        file_lock = asyncio.Lock()

        pending = [
            (case, rep)
            for rep in range(repeats)
            for case in cases
            if (case.case_id, rep) not in done_keys
        ]

        async def _run_one(case: EvalCase, rep: int) -> None:
            nonlocal cumulative_cost, cost_stopped
            async with sem:
                if self.max_cost_cny is not None and cumulative_cost >= self.max_cost_cny:
                    cost_stopped = True
                    return
                rec = await execute_fn(case, rep)
                row = rec.to_dict()
                async with file_lock:
                    records.append(row)
                    cumulative_cost += float(row.get("cost_cny") or 0.0)
                    if output_jsonl is not None:
                        with output_jsonl.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                            handle.flush()

        await asyncio.gather(*(_run_one(case, rep) for case, rep in pending))
        return {
            "records": records,
            "cost_stopped": cost_stopped,
            "summary": summarize_agent_records(records, repeats=repeats),
        }


def summarize_agent_records(records: list[dict[str, Any]], *, repeats: int = 1) -> dict[str, Any]:
    """Summarize Layer 2, Layer 3, and Layer 4 metrics across CaseRunRecord dicts."""
    if not records:
        return {"runs": 0}
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_case[r["case_id"]].append(r)

    n_cases = len(by_case)
    pass_1_list, pass_k_list, pow_k_list = [], [], []
    observed_all_k = 0
    for case_rows in by_case.values():
        n = len(case_rows)
        c = sum(1 for r in case_rows if r["grade"]["passed"])
        k = min(repeats, n)
        pass_1_list.append(pass_at_k(n, c, 1))
        pass_k_list.append(pass_at_k(n, c, k))
        pow_k_list.append(pass_pow_k(n, c, k))
        if c == n and n >= repeats:
            observed_all_k += 1

    total_runs = len(records)
    passed_runs = sum(1 for r in records if r["grade"]["passed"])
    total_cost = sum(float(r.get("cost_cny") or 0.0) for r in records)

    faiths = [r["grade"]["faithfulness"] for r in records if r["grade"].get("faithfulness") is not None]
    relevancies = [r["grade"]["answer_relevancy"] for r in records if r["grade"].get("answer_relevancy") is not None]
    cit_precs = [r["grade"]["citation_precision"] for r in records if r["grade"].get("citation_precision") is not None]
    cit_recs = [r["grade"]["citation_recall"] for r in records if r["grade"].get("citation_recall") is not None]

    turn_p50s = [float(r["latency_breakdown_ms"]["turn_total_ms"]) for r in records if r["latency_breakdown_ms"].get("turn_total_ms") is not None]
    ttfts = [float(r["latency_breakdown_ms"]["llm_ttft_ms"]) for r in records if r["latency_breakdown_ms"].get("llm_ttft_ms") is not None]

    by_slice: dict[str, dict[str, Any]] = {}
    for split_key in sorted({str(r.get("split") or "unknown") for r in records}):
        sub = [r for r in records if str(r.get("split") or "unknown") == split_key]
        if sub:
            by_slice[split_key] = {
                "runs": len(sub),
                "pass_rate": round(sum(1 for r in sub if r["grade"]["passed"]) / len(sub), 4),
                "tool_f1": round(mean(r["grade"]["tool_f1"] for r in sub), 4),
                "faithfulness": round(mean(r["grade"]["faithfulness"] for r in sub if r["grade"].get("faithfulness") is not None), 4)
                if any(r["grade"].get("faithfulness") is not None for r in sub)
                else None,
            }

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.get("category", "unknown") for r in records}):
        sub = [r for r in records if r.get("category", "unknown") == cat]
        by_category[cat] = {
            "runs": len(sub),
            "pass_rate": round(sum(1 for r in sub if r["grade"]["passed"]) / len(sub), 4),
            "tool_f1": round(mean(r["grade"]["tool_f1"] for r in sub), 4),
        }

    total_prompt = sum(float(r.get("prompt_tokens") or 0) for r in records)
    total_cached = sum(float(r.get("cached_input_tokens") or 0) for r in records)

    return {
        "cases": n_cases,
        "repeats": repeats,
        "runs": total_runs,
        "passed_runs": passed_runs,
        "pass_at_1": round(mean(pass_1_list), 4),
        "pass_at_k": round(mean(pass_k_list), 4),
        "pass_pow_k_est": round(mean(pow_k_list), 4),
        "pass_pow_k_observed": round(observed_all_k / n_cases, 4) if n_cases else 0.0,
        "db_state_pass_rate": round(sum(1 for r in records if r["grade"]["db_ok"]) / total_runs, 4),
        "safety_violations": sum(int(r["grade"]["safety_violations"]) for r in records),
        "citation_violations": sum(int(r["grade"]["citation_violations"]) for r in records),
        "tool_precision": round(mean(r["grade"]["tool_precision"] for r in records), 4),
        "tool_recall": round(mean(r["grade"]["tool_recall"] for r in records), 4),
        "tool_f1": round(mean(r["grade"]["tool_f1"] for r in records), 4),
        "arg_accuracy": round(mean(r["grade"]["arg_accuracy"] for r in records), 4),
        "redundant_call_rate": round(mean(r["grade"]["redundant_call_rate"] for r in records), 4),
        "faithfulness": round(mean(faiths), 4) if faiths else None,
        "hallucination_rate": round(1.0 - mean(faiths), 4) if faiths else None,
        "citation_precision": round(mean(cit_precs), 4) if cit_precs else None,
        "citation_recall": round(mean(cit_recs), 4) if cit_recs else None,
        "answer_relevancy": round(mean(relevancies), 4) if relevancies else None,
        "avg_llm_rounds": round(mean(r["llm_rounds"] for r in records), 2),
        "avg_tools_injected": round(mean(r["tools_injected_avg"] for r in records), 2),
        "routing_fallback_rate": round(sum(1 for r in records if r["routing_fallback"]) / total_runs, 4),
        "avg_prompt_tokens": round(mean(r["prompt_tokens"] for r in records), 1),
        "avg_cached_input_tokens": round(total_cached / total_runs, 1),
        "prefix_cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
        "avg_completion_tokens": round(mean(r["completion_tokens"] for r in records), 1),
        "total_cost_cny": round(total_cost, 4),
        "cost_per_success_cny": cost_per_successful_task(total_cost, passed_runs),
        "latency_turn_ms": latency_percentiles(turn_p50s),
        "latency_ttft_ms": latency_percentiles(ttfts),
        "by_split": by_slice,
        "by_category": by_category,
    }


def _esci_product_text(row: dict[str, Any], max_chars: int = 750) -> str:
    parts = [
        str(row.get("title") or "").strip(),
        f"Brand: {row['brand']}" if row.get("brand") else "",
        f"Color: {row['color']}" if row.get("color") else "",
        str(row.get("bullet_point") or "").strip(),
        str(row.get("description") or "").strip(),
    ]
    return "\n".join(p for p in parts if p)[:max_chars]


def evaluate_esci_suite(
    queries_path: Path,
    corpus_path: Path,
    *,
    top_k: int = 50,
    rerank_top_n: int = 25,
    use_reranker: bool = True,
) -> dict[str, Any]:
    """Evaluate full-corpus retrieval on real human Amazon ESCI queries with slice breakdown."""
    with Path(queries_path).open("r", encoding="utf-8") as q_stream:
        raw_queries = [json.loads(line) for line in q_stream if line.strip()]
    query_slices = {str(r["query_id"]): str(r.get("query_slice") or "general") for r in raw_queries}
    queries = load_esci_jsonl(Path(queries_path))

    corpus_docs: list[dict[str, Any]] = []
    corpus_texts: dict[str, str] = {}
    with Path(corpus_path).open("r", encoding="utf-8") as c_stream:
        for line in c_stream:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = str(row["product_id"])
            text = _esci_product_text(row)
            corpus_docs.append({"id": pid, "text": text})
            corpus_texts[pid] = text

    bm25 = BM25Index(corpus_docs)
    bm25.search(queries[0].text, limit=1)

    reranker = load_default_reranker("minilm") if use_reranker else None
    if reranker is not None:
        reranker.score_pairs([("warmup", "warmup text")], batch_size=1)
    normalizer = DeterministicQueryNormalizer()

    strategies = (
        ("bm25_only", "bm25_rewrite_rrf", "bm25_plus_minilm", "bm25_rewrite_plus_minilm")
        if reranker is not None
        else ("bm25_only", "bm25_rewrite_rrf")
    )
    per_query: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    latencies: dict[str, list[float]] = {s: [] for s in strategies}

    def _bm25_ids(qtext: str, lim: int) -> list[str]:
        return [doc["id"] for doc, _ in bm25.search(qtext, limit=lim)]

    for q in queries:
        sl = query_slices.get(q.query_id, "general")
        t0 = perf_counter()
        lex = _bm25_ids(q.text, top_k)
        lex_ms = (perf_counter() - t0) * 1000.0

        t_rw = perf_counter()
        rw_lex, rw_info = multi_query_rrf_search(
            q.text,
            _bm25_ids,
            doc_text_fn=corpus_texts.get,
            rewriter=normalizer,
            limit=top_k,
        )
        rw_ms = (perf_counter() - t_rw) * 1000.0

        rankings: dict[str, tuple[list[str], float]] = {
            "bm25_only": (lex, lex_ms),
            "bm25_rewrite_rrf": (rw_lex, rw_ms),
        }
        if reranker is not None:
            pool = lex[:rerank_top_n]
            tail = lex[rerank_top_n:]
            t1 = perf_counter()
            reranked = [pid for pid, _ in reranker.rerank(q.text, [(pid, corpus_texts.get(pid, pid)) for pid in pool])]
            rr_ms = lex_ms + (perf_counter() - t1) * 1000.0
            rankings["bm25_plus_minilm"] = (reranked + tail, rr_ms)

            rw_pool = rw_lex[:rerank_top_n]
            rw_tail = rw_lex[rerank_top_n:]
            t2 = perf_counter()
            rw_scored = reranker.rerank(rw_info.positive_query, [(pid, corpus_texts.get(pid, pid)) for pid in rw_pool])
            if rw_info.excluded_terms:
                adj = []
                for pid, sc in rw_scored:
                    txt = corpus_texts.get(pid, "")
                    pen = 2.0 if any(_mentions_excluded_positively(txt, term) for term in rw_info.excluded_terms) else 0.0
                    adj.append((pid, sc - pen))
                rw_scored = sorted(adj, key=lambda item: (-item[1], item[0]))
            rw_reranked = [pid for pid, _ in rw_scored]
            rw_rr_ms = rw_ms + (perf_counter() - t2) * 1000.0
            rankings["bm25_rewrite_plus_minilm"] = (rw_reranked + rw_tail, rw_rr_ms)

        for s_name, (ranking, elapsed_ms) in rankings.items():
            latencies[s_name].append(elapsed_ms)
            per_query[s_name].append(
                {
                    "query_id": q.query_id,
                    "slice": sl,
                    "precision_at_5": precision_at_k(ranking, q.graded_relevance, 5),
                    "recall_at_5": recall_at_k(ranking, q.graded_relevance, 5),
                    "recall_at_50": recall_at_k(ranking, q.graded_relevance, 50),
                    "hit_at_5": hit_rate_at_k(ranking, q.graded_relevance, 5),
                    "mrr_at_10": mrr_at_k(ranking, q.graded_relevance, 10),
                    "ndcg_at_5": ndcg_at_k(ranking, q.graded_relevance, 5),
                    "ndcg_at_10": ndcg_at_k(ranking, q.graded_relevance, 10),
                    "map_at_10": map_at_k(ranking, q.graded_relevance, 10),
                }
            )

    metric_keys = (
        "precision_at_5",
        "recall_at_5",
        "recall_at_50",
        "hit_at_5",
        "mrr_at_10",
        "ndcg_at_5",
        "ndcg_at_10",
        "map_at_10",
    )

    def _agg(rows: list[dict[str, Any]], lats: list[float]) -> dict[str, Any]:
        if not rows:
            return {"queries": 0}
        out: dict[str, Any] = {"queries": len(rows)}
        for m in metric_keys:
            out[m] = round(mean(r[m] for r in rows), 4)
        out["latency"] = latency_percentiles(lats)
        return out

    all_slices = sorted({r["slice"] for r in per_query["bm25_only"]})
    slices_out: dict[str, Any] = {"all": {}}
    for s_name in strategies:
        slices_out["all"][s_name] = _agg(per_query[s_name], latencies[s_name])
    for sl in all_slices:
        slices_out[sl] = {}
        for s_name in strategies:
            idx = [i for i, r in enumerate(per_query[s_name]) if r["slice"] == sl]
            slices_out[sl][s_name] = _agg(
                [per_query[s_name][i] for i in idx],
                [latencies[s_name][i] for i in idx],
            )

    sig: dict[str, Any] = {}
    if per_query["bm25_only"]:
        sig["bm25_rewrite_rrf_vs_bm25_only"] = {
            "mrr_at_10": paired_bootstrap_diff_ci(
                [r["mrr_at_10"] for r in per_query["bm25_only"]],
                [r["mrr_at_10"] for r in per_query["bm25_rewrite_rrf"]],
            ),
            "ndcg_at_5": paired_bootstrap_diff_ci(
                [r["ndcg_at_5"] for r in per_query["bm25_only"]],
                [r["ndcg_at_5"] for r in per_query["bm25_rewrite_rrf"]],
            ),
        }
        neg_base = [r for r in per_query["bm25_only"] if r["slice"] == "negation_or_exclusion"]
        neg_rw = [r for r in per_query["bm25_rewrite_rrf"] if r["slice"] == "negation_or_exclusion"]
        if neg_base and neg_rw:
            sig["negation_slice_rewrite_vs_bm25"] = {
                "mrr_at_10": paired_bootstrap_diff_ci(
                    [r["mrr_at_10"] for r in neg_base],
                    [r["mrr_at_10"] for r in neg_rw],
                ),
                "ndcg_at_5": paired_bootstrap_diff_ci(
                    [r["ndcg_at_5"] for r in neg_base],
                    [r["ndcg_at_5"] for r in neg_rw],
                ),
            }
    if reranker is not None and per_query["bm25_only"]:
        sig["bm25_rewrite_plus_minilm_vs_bm25_only"] = {
            "mrr_at_10": paired_bootstrap_diff_ci(
                [r["mrr_at_10"] for r in per_query["bm25_only"]],
                [r["mrr_at_10"] for r in per_query["bm25_rewrite_plus_minilm"]],
            ),
            "ndcg_at_5": paired_bootstrap_diff_ci(
                [r["ndcg_at_5"] for r in per_query["bm25_only"]],
                [r["ndcg_at_5"] for r in per_query["bm25_rewrite_plus_minilm"]],
            ),
        }

    return {
        "schema": "omnishop-esci-benchmark-v1",
        "queries_total": len(queries),
        "corpus_products": len(corpus_docs),
        "splits": slices_out,
        "significance": sig,
    }
