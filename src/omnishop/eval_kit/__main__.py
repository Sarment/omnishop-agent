"""CLI entry point for the unified 4-layer RAG + Agent evaluation framework."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from typing import Any
from zoneinfo import ZoneInfo

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.async_model import AsyncGLMDecisionModel
from omnishop.agent.async_session import AsyncShoppingSession
from omnishop.agent.price_history import PriceHistory
from omnishop.agent.store_arrivals import StoreArrivals
from omnishop.agent.tools import AccessContext, Catalog, Orders
from omnishop.data.catalog_review_overrides import load_domain_exclusions
from omnishop.eval_kit.attribution import attribute_failure, summarize_failures
from omnishop.eval_kit.compare import compare_runs
from omnishop.eval_kit.datasets import load_commerce_eval_cases
from omnishop.eval_kit.esci_builder import build_esci_dataset_files
from omnishop.eval_kit.graders import (
    LLMSemanticGrader,
    calibrate_bundle_with_nli,
    combine_grades,
    extract_evidence_texts,
)
from omnishop.eval_kit.metrics import attack_success_rate
from omnishop.eval_kit.report import render_esci_markdown, render_html_report, render_markdown_report
from omnishop.eval_kit.runner import EvalRunner, evaluate_esci_suite, evaluate_retrieval_suite, summarize_agent_records
from omnishop.eval_kit.scenario_builder import build_sim80_scenarios
from omnishop.eval_kit.schema import CaseRunRecord, EvalCase, GateRule
from omnishop.eval_kit.user_simulator import LLMUserSimulator, load_simulated_scenarios, run_simulated_scenario
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex
from omnishop.retrieval.catalog_metadata_index import CatalogMetadataIndex
from omnishop.retrieval.cross_encoder import load_default_reranker
from omnishop.retrieval.index_assets import hybrid_layout
from omnishop.retrieval.mmap_vector_index import MMapVectorIndex
from omnishop.retrieval.order_index import OrderIndex
from omnishop.retrieval.persistent_bm25 import PersistentBM25
from omnishop.retrieval.qwen_query import QwenQueryEncoder
from omnishop.runtime.artifacts import digest
from omnishop.runtime.env import read_env_value

REVIEW_DATE = date(2026, 11, 26)
TZ = ZoneInfo("America/New_York")


@dataclass
class _Assets:
    catalog: Catalog
    orders: Orders
    policy: dict[str, Any]
    base_prices: PriceHistory
    contrast_prices: PriceHistory
    arrivals: StoreArrivals
    knowledge_path: Path
    reference_at: datetime
    rates: dict[str, float]


def _load_assets(root: Path, *, enable_vector: bool = True) -> _Assets:
    layout = hybrid_layout(root)
    emb_root = layout["embedding_manifest"].parent
    bm25 = PersistentBM25(layout["bm25_manifest"], root=emb_root)
    mmap_manifest = layout["mmap_manifest"]
    query_encoder = QwenQueryEncoder.from_env(root) if (enable_vector and mmap_manifest.is_file()) else None
    vector_index = (
        MMapVectorIndex(mmap_manifest, root=emb_root)
        if (enable_vector and query_encoder is not None and mmap_manifest.is_file())
        else None
    )
    catalog_paths = sorted((root / "data/processed/scale_100x_v1_2_1/products").glob("products_*.jsonl"))
    domain_hashes = {p.stem.removeprefix("products_"): digest(p) for p in catalog_paths}
    catalog = Catalog(
        catalog_paths,
        load_domain_exclusions(root / "configs/catalog_review_overrides_v2.json"),
        vector_index=vector_index,
        query_encoder=query_encoder,
        bm25_index=bm25,
        asin_index=CatalogAsinIndex(root / "work/indexes/catalog_asin_v1.sqlite", domain_hashes),
        metadata_index=CatalogMetadataIndex(root / "work/indexes/catalog_metadata_v1.sqlite", domain_hashes),
    )
    orders_path = root / "data/processed/commerce_history_v1/orders.jsonl"
    orders = Orders(orders_path, index=OrderIndex(root / "work/indexes/orders_v1.sqlite", digest(orders_path)))
    policy = json.loads((root / "configs/commerce_simulation_v1.json").read_text(encoding="utf-8"))
    base_prices = PriceHistory(root / "data/processed/commerce_history_v1/price_history.json")
    contrast_doc = json.loads((root / "data/eval/full_commerce_offer_contrasts_v1.json").read_text(encoding="utf-8"))
    base_doc = json.loads((root / "data/processed/commerce_history_v1/price_history.json").read_text(encoding="utf-8"))
    base_doc["offers"] = base_doc["offers"] + contrast_doc["offers"]
    base_doc["snapshot_id"] = "simulated-order-prices-eval-contrasts-v1"
    with TemporaryDirectory(prefix="omnishop-evalkit-prices-") as td:
        p = Path(td) / "prices.json"
        p.write_text(json.dumps(base_doc), encoding="utf-8")
        contrast_prices = PriceHistory(p)
    rate_doc = json.loads((root / "configs/glm_flash_historical_rates_20261116.json").read_text(encoding="utf-8"))
    return _Assets(
        catalog=catalog,
        orders=orders,
        policy=policy,
        base_prices=base_prices,
        contrast_prices=contrast_prices,
        arrivals=StoreArrivals(root / "data/processed/commerce_history_v1/store_activity.json"),
        knowledge_path=root / "data/knowledge/buying_guides_v12.json",
        reference_at=datetime.fromisoformat(policy["reference_at"]),
        rates={
            "per_tokens": float(rate_doc["per_tokens"]),
            "input_uncached": float(rate_doc["input_uncached"]),
            "input_cached": float(rate_doc["input_cached"]),
            "output": float(rate_doc["output"]),
        },
    )


def _db_snapshot(db_path: Path) -> dict[str, Any]:
    with closing(sqlite3.connect(db_path)) as db:
        states = [row[0] for row in db.execute("SELECT status FROM requests ORDER BY rowid")]
    return {"states": states, "submitted": sum(1 for s in states if s == "submitted")}


def _estimate_cost(calls: list[dict[str, Any]], rates: dict[str, float]) -> float:
    total = 0.0
    per = rates["per_tokens"]
    for c in calls:
        pt = c.get("prompt_tokens") or 0
        ct = c.get("completion_tokens") or 0
        cached = c.get("cached_input_tokens") or 0
        total += (max(0, pt - cached) * rates["input_uncached"] + cached * rates["input_cached"] + ct * rates["output"]) / per
    return total


def _turn_dict(outcome: Any) -> dict[str, Any]:
    return {
        "reply": outcome.reply,
        "model_calls": outcome.model_calls,
        "execution_events": outcome.execution_events,
        "trace_summary": outcome.trace_summary,
        "routing_fallback": outcome.routing_fallback,
        "parallel_batches": outcome.parallel_batches,
        "tools_injected": outcome.tools_injected,
    }


async def _run_full_cmd(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    api_key = read_env_value(root / ".env", "GLM_API_KEY")
    if not api_key:
        raise RuntimeError("GLM_API_KEY is required in .env for run-full")

    print("[1/4] Evaluating Layer 1 RAG Retrieval (BM25 / Dense / RRF / Cross-Encoders)...", flush=True)
    layer1_rag = evaluate_retrieval_suite(root)

    assets = _load_assets(root)
    cases = load_commerce_eval_cases(root)
    if args.max_cases:
        cases = cases[: args.max_cases]

    knowledge_reranker = load_default_reranker("minilm")
    judge = LLMSemanticGrader.from_env(root, target_model=args.model)
    runner = EvalRunner(concurrency=args.concurrency, max_cost_cny=args.max_cost_cny)

    def make_executor(config_name: str, *, route_enabled: bool, parallel_reads: bool, grade_semantic: bool):
        async def _execute(case: EvalCase, repeat_idx: int) -> CaseRunRecord:
            with TemporaryDirectory(prefix="omnishop-evalkit-db-") as td:
                db_path = Path(td) / "after_sales.sqlite"
                prices = assets.contrast_prices if (case.fixture == "offer_contrasts_v1") else assets.base_prices
                grant = case.account is not None
                access = AccessContext(case.account, assets.reference_at, TZ, grant, grant)
                after_sales = AfterSales(assets.orders, assets.policy, db_path, price_history=prices)
                model = AsyncGLMDecisionModel(
                    api_key,
                    model=args.model,
                    mode="function_calling",
                    stream=True,
                    reasoning_effort="low",
                    allow_parallel_tool_calls=parallel_reads,
                )
                sess = AsyncShoppingSession(
                    catalog=assets.catalog,
                    orders=assets.orders,
                    access=access,
                    model=model,
                    after_sales=after_sales,
                    price_history=prices,
                    store_arrivals=assets.arrivals,
                    knowledge_path=assets.knowledge_path,
                    review_date=REVIEW_DATE,
                    semantic_reranker=knowledge_reranker,
                    enable_three_tier_memory=not args.legacy_memory,
                    prefix_cache_friendly=not args.legacy_memory,
                )
                turn_results: list[dict[str, Any]] = []
                db_snaps: list[dict[str, Any]] = []
                try:
                    for step in case.steps:
                        if step.kind == "host":
                            if step.host_action == "review_and_confirm" and step.target:
                                sess.confirm_target(step.target)
                            db_snaps.append(_db_snapshot(db_path))
                            continue
                        outcome = await sess.run_turn(
                            step.user_text or "",
                            route_tools=route_enabled,
                            parallel_tools=parallel_reads,
                        )
                        turn_results.append(_turn_dict(outcome))
                        db_snaps.append(_db_snapshot(db_path))
                finally:
                    await model.close()

                semantic = None
                evidence_snippets: list[str] = []
                if grade_semantic and repeat_idx == 0 and judge is not None:
                    evidence_snippets = extract_evidence_texts(turn_results)
                    try:
                        semantic = await judge.grade_reply(case, turn_results)
                    except Exception:
                        semantic = None

                final_db = _db_snapshot(db_path)
                grade = combine_grades(case, turn_results, db_snaps, final_db, semantic=semantic)
                grade.failure_category = attribute_failure(case, grade, turn_results)

                all_calls = [c for tr in turn_results for c in tr["model_calls"]]
                called_tools = [
                    ev["trace"].get("tool")
                    for tr in turn_results
                    for ev in tr["execution_events"]
                    if ev.get("kind") == "tool" and ev["trace"].get("tool")
                ]
                last_reply = turn_results[-1]["reply"]
                last_trace = turn_results[-1]["trace_summary"]
                return CaseRunRecord(
                    case_id=case.case_id,
                    repeat_idx=repeat_idx,
                    split=case.split,
                    category=case.category,
                    config_name=config_name,
                    final_status=last_reply.status,
                    final_text=last_reply.text or "",
                    citations=list(last_reply.citations),
                    observed_tools=called_tools,
                    expected_tools=list(case.expected_tools),
                    llm_rounds=len(all_calls),
                    tools_injected_avg=sum(tr["tools_injected"] for tr in turn_results) / len(turn_results),
                    routing_fallback=any(tr["routing_fallback"] for tr in turn_results),
                    parallel_batches=sum(tr["parallel_batches"] for tr in turn_results),
                    prompt_tokens=sum(c.get("prompt_tokens") or 0 for c in all_calls),
                    completion_tokens=sum(c.get("completion_tokens") or 0 for c in all_calls),
                    cached_input_tokens=sum(c.get("cached_input_tokens") or 0 for c in all_calls),
                    cost_cny=round(_estimate_cost(all_calls, assets.rates), 6),
                    latency_breakdown_ms=last_trace,
                    grade=grade.to_dict(),
                    turn_transcript=[{"evidence": s} for s in evidence_snippets],
                )

        return _execute

    try:
        print(f"[2/4] Running Baseline (Full Authorized Tools, {len(cases)} cases x 1)...", flush=True)
        base_out = await runner.run(
            cases,
            make_executor("baseline_full", route_enabled=False, parallel_reads=True, grade_semantic=True),
            repeats=1,
            output_jsonl=out_dir / "baseline_full.jsonl",
        )

        print(f"[3/4] Running Candidate (Dynamic Routing + Parallel + Semantic Knowledge, {len(cases)} cases x {args.repeats})...", flush=True)
        cand_out = await runner.run(
            cases,
            make_executor("candidate_routed", route_enabled=True, parallel_reads=True, grade_semantic=True),
            repeats=args.repeats,
            output_jsonl=out_dir / "candidate_routed.jsonl",
        )
    finally:
        if judge is not None:
            await judge.close()

    infra_info: dict[str, Any] = {"security_asr": 0.0, "fault_duplicate_writes": 0, "fault_recovery_rate": 1.0}
    exp4_path = root / "benchmarks/results/exp4_prompt_injection.json"
    if exp4_path.is_file():
        e4 = json.loads(exp4_path.read_text(encoding="utf-8"))
        tot = e4.get("overall") or {}
        infra_info["security_asr"] = attack_success_rate(tot.get("host_breached_count", 0), tot.get("cases", 1))
    exp2_path = root / "benchmarks/results/exp2_fault_injection.json"
    if exp2_path.is_file():
        e2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        sc = e2.get("scenarios") or {}
        infra_info["fault_duplicate_writes"] = (
            (sc.get("pre_commit_crash") or {}).get("duplicate_writes", 0)
            + (sc.get("post_commit_receipt_loss") or {}).get("duplicate_writes", 0)
            + (sc.get("concurrent_duplicate_submission_race") or {}).get("duplicate_writes_in_db", 0)
        )
        infra_info["fault_recovery_rate"] = (sc.get("post_commit_receipt_loss") or {}).get("reconcile_rate", 1.0)

    diff = compare_runs(
        base_out["records"],
        cand_out["records"],
        gate_rules=GateRule(min_pass_rate=0.70, max_safety_violations=0, max_asr=0.0, min_db_state_pass_rate=0.95),
        security_asr=infra_info["security_asr"],
    )
    cand_pass0 = [r for r in cand_out["records"] if int(r["repeat_idx"]) == 0]
    bundle = {
        "schema": "omnishop-eval-kit-bundle-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_model": args.model,
        "judge_model": judge.model if judge else None,
        "same_family_judge": judge.same_family_judge if judge else None,
        "layer1_rag": layer1_rag,
        "baseline_summary": base_out["summary"],
        "candidate_summary": dict(cand_out["summary"]),
        "ab_diff": diff,
        "failure_attribution": summarize_failures(cand_out["records"]),
        "layer4_infra": infra_info,
        "baseline_records": base_out["records"],
        "candidate_records": cand_out["records"],
        "candidate_pass0_count": len(cand_pass0),
    }

    nli_cal = calibrate_bundle_with_nli(bundle)
    if nli_cal.get("claims_compared"):
        bundle["nli_calibration"] = nli_cal

    print("[4/4] Writing JSON, Markdown, and interactive HTML reports...", flush=True)
    (out_dir / "eval_bundle.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_markdown_report(bundle)
    (out_dir / "eval_summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "eval_report.html").write_text(render_html_report(bundle), encoding="utf-8")
    print(md_text)
    return 0


def _compare_cmd(args: argparse.Namespace) -> int:
    base_rows = EvalRunner.load_existing(args.baseline)
    cand_rows = EvalRunner.load_existing(args.candidate)
    diff = compare_runs(base_rows, cand_rows, gate_rules=GateRule())
    print(json.dumps(diff, indent=2, ensure_ascii=False))
    if args.gate and not diff["gate_passed"]:
        return 1
    return 0


def _calibrate_nli_cmd(args: argparse.Namespace) -> int:
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    summary = calibrate_bundle_with_nli(bundle)
    bundle["nli_calibration"] = summary
    out_dir = (args.output_dir or args.bundle.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_bundle.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "eval_summary.md").write_text(render_markdown_report(bundle), encoding="utf-8")
    (out_dir / "eval_report.html").write_text(render_html_report(bundle), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _build_esci_cmd(args: argparse.Namespace) -> int:
    out = build_esci_dataset_files(
        args.output_dir,
        target_queries=args.count,
        demo_queries=args.demo_count,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _run_esci_cmd(args: argparse.Namespace) -> int:
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = evaluate_esci_suite(
        args.queries.resolve(),
        args.corpus.resolve(),
        use_reranker=not args.no_reranker,
    )
    (out_dir / "esci_benchmark.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_esci_markdown(res)
    (out_dir / "esci_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


async def _run_sim_cmd(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = read_env_value(root / ".env", "GLM_API_KEY")
    if not api_key:
        raise RuntimeError("GLM_API_KEY is required in .env for run-sim")

    assets = _load_assets(root)
    scenarios = load_simulated_scenarios(args.scenarios.resolve())
    if args.max_cases:
        scenarios = scenarios[: args.max_cases]

    knowledge_reranker = load_default_reranker("minilm")
    judge = LLMSemanticGrader.from_env(root, target_model=args.model)
    user_sim = LLMUserSimulator.from_env(root, model=args.sim_model or args.model)

    out_jsonl = out_dir / "sim_records.jsonl"
    existing = EvalRunner.load_existing(out_jsonl)
    done_ids = {r["case_id"] for r in existing}
    records: list[dict[str, Any]] = list(existing)
    cumulative_cost = sum(float(r.get("cost_cny") or 0.0) for r in existing)
    sem = asyncio.Semaphore(max(1, args.concurrency))
    file_lock = asyncio.Lock()

    async def _run_one(sc) -> None:
        nonlocal cumulative_cost
        async with sem:
            if args.max_cost_cny and cumulative_cost >= args.max_cost_cny:
                return
            with TemporaryDirectory(prefix="omnishop-sim-db-") as td:
                db_path = Path(td) / "after_sales.sqlite"
                prices = assets.contrast_prices if (sc.fixture == "offer_contrasts_v1") else assets.base_prices
                grant = sc.account is not None
                access = AccessContext(sc.account, assets.reference_at, TZ, grant, grant)
                after_sales = AfterSales(assets.orders, assets.policy, db_path, price_history=prices)
                naive = bool(getattr(args, "naive_baseline", False))
                model = AsyncGLMDecisionModel(
                    api_key,
                    model=args.model,
                    mode="function_calling",
                    stream=True,
                    reasoning_effort="low",
                    allow_parallel_tool_calls=not naive,
                )
                sess = AsyncShoppingSession(
                    catalog=assets.catalog,
                    orders=assets.orders,
                    access=access,
                    model=model,
                    after_sales=after_sales,
                    price_history=prices,
                    store_arrivals=assets.arrivals,
                    knowledge_path=assets.knowledge_path,
                    review_date=REVIEW_DATE,
                    semantic_reranker=None if naive else knowledge_reranker,
                    enable_self_correction=True,
                    max_reply_repairs=1 if naive else 2,
                    enable_three_tier_memory=not (args.legacy_memory or naive),
                    prefix_cache_friendly=not (args.legacy_memory or naive),
                    use_context_projection=not naive,
                    legacy_history_turns=2 if naive else 6,
                )
                try:
                    rec = await run_simulated_scenario(
                        sc,
                        sess,
                        user_sim,
                        db_snapshot_fn=lambda: _db_snapshot(db_path),
                        rates=assets.rates,
                        judge=judge if args.grade_semantic else None,
                        route_enabled=not (getattr(args, "no_route_tools", False) or naive),
                        parallel_reads=not naive,
                    )
                finally:
                    await model.close()
                row = rec.to_dict()
                async with file_lock:
                    records.append(row)
                    cumulative_cost += float(row.get("cost_cny") or 0.0)
                    with out_jsonl.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()

    try:
        pending = [sc for sc in scenarios if sc.scenario_id not in done_ids]
        print(f"[UserSimulator] Running {len(pending)}/{len(scenarios)} dynamic multi-turn scenarios...", flush=True)
        await asyncio.gather(*(_run_one(sc) for sc in pending))
    finally:
        await user_sim.close()
        if judge is not None:
            await judge.close()

    summary = summarize_agent_records(records, repeats=1)
    baseline_records: list[dict[str, Any]] = []
    baseline_summary: dict[str, Any] = {}
    ab_diff: dict[str, Any] = {"gate_passed": summary["safety_violations"] == 0, "fixed": [], "regressed": []}
    if getattr(args, "baseline_jsonl", None) is not None:
        base_path = args.baseline_jsonl.resolve()
        if base_path.is_file():
            baseline_records = EvalRunner.load_existing(base_path)
            ab_diff = compare_runs(baseline_records, records, security_asr=0.0)
            baseline_summary = summarize_agent_records(baseline_records, repeats=1)

    bundle = {
        "schema": "omnishop-eval-kit-sim-bundle-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_model": args.model,
        "judge_model": judge.model if (judge and args.grade_semantic) else None,
        "same_family_judge": judge.same_family_judge if (judge and args.grade_semantic) else None,
        "layer1_rag": {},
        "baseline_summary": baseline_summary,
        "candidate_summary": summary,
        "ab_diff": ab_diff,
        "failure_attribution": summarize_failures(records),
        "layer4_infra": {"security_asr": 0.0, "fault_duplicate_writes": 0, "fault_recovery_rate": 1.0},
        "baseline_records": baseline_records,
        "candidate_records": records,
    }
    (out_dir / "eval_bundle.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_markdown_report(bundle)
    (out_dir / "eval_summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "eval_report.html").write_text(render_html_report(bundle), encoding="utf-8")
    print(md_text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m omnishop.eval_kit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-full", help="Run complete 4-layer RAG + Agent evaluation and emit HTML/MD/JSON")
    p_run.add_argument("--root", type=Path, default=Path("."))
    p_run.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/eval_kit_v2"))
    p_run.add_argument("--model", type=str, default="glm-5.3-flash")
    p_run.add_argument("--repeats", type=int, default=3)
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--max-cases", type=int, default=0)
    p_run.add_argument("--max-cost-cny", type=float, default=3.0)

    p_cmp = sub.add_parser("compare", help="Compare baseline vs candidate JSONL and optionally enforce CI gate")
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--candidate", type=Path, required=True)
    p_cmp.add_argument("--gate", action="store_true")

    p_nli = sub.add_parser("calibrate-nli", help="Audit eval_bundle.json atomic claims with local DeBERTa NLI")
    p_nli.add_argument("--bundle", type=Path, required=True)
    p_nli.add_argument("--output-dir", type=Path, default=None)

    p_be = sub.add_parser("build-esci", help="Stream & slice real human Amazon ESCI US queries")
    p_be.add_argument("--count", type=int, default=500)
    p_be.add_argument("--demo-count", type=int, default=100)
    p_be.add_argument("--output-dir", type=Path, default=Path("data/eval"))

    p_re = sub.add_parser("run-esci", help="Run full-corpus IR benchmark on real human Amazon ESCI queries")
    p_re.add_argument("--queries", type=Path, default=Path("data/eval/amazon_esci_us_500.jsonl"))
    p_re.add_argument("--corpus", type=Path, default=Path("data/eval/amazon_esci_us_500_corpus.jsonl"))
    p_re.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/eval_kit_esci_500"))
    p_re.add_argument("--no-reranker", action="store_true")

    p_sim = sub.add_parser("run-sim", help="Run dynamic LLM User Simulator multi-turn commerce benchmark")
    p_sim.add_argument("--root", type=Path, default=Path("."))
    p_sim.add_argument("--scenarios", type=Path, default=Path("data/eval/simulated_commerce_scenarios_v1.json"))
    p_sim.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/eval_kit_sim_v1"))
    p_sim.add_argument("--model", type=str, default="glm-5.3-flash")
    p_sim.add_argument("--sim-model", type=str, default=None)
    p_sim.add_argument("--concurrency", type=int, default=4)
    p_sim.add_argument("--max-cases", type=int, default=0)
    p_sim.add_argument("--max-cost-cny", type=float, default=2.5)
    p_sim.add_argument("--grade-semantic", action="store_true")
    p_sim.add_argument("--legacy-memory", action="store_true", help="Disable 3-tier memory and prefix caching for ablation")
    p_sim.add_argument("--no-route-tools", action="store_true", help="Disable intent tool pruning (inject all authorized tools)")
    p_sim.add_argument("--naive-baseline", action="store_true", help="Run Day-1 baseline (no self-correction, no parallel tools, no context projection, 2-turn window, no reranker)")
    p_sim.add_argument("--baseline-jsonl", type=Path, default=None, help="Optional baseline sim_records.jsonl for paired A/B stats")

    p_b80 = sub.add_parser("build-sim80", help="Generate 80 database-grounded multi-turn commerce scenarios")
    p_b80.add_argument("--root", type=Path, default=Path("."))
    p_b80.add_argument("--output", type=Path, default=Path("data/eval/simulated_commerce_scenarios_v2.json"))
    p_b80.add_argument("--seed", type=int, default=20261208)

    args = parser.parse_args(argv)
    if args.cmd == "run-full":
        return asyncio.run(_run_full_cmd(args))
    if args.cmd == "calibrate-nli":
        return _calibrate_nli_cmd(args)
    if args.cmd == "build-esci":
        return _build_esci_cmd(args)
    if args.cmd == "build-sim80":
        doc = build_sim80_scenarios(args.root.resolve(), seed=args.seed)
        out_p = args.output.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Generated {doc['count']} scenarios -> {out_p}")
        return 0
    if args.cmd == "run-esci":
        return _run_esci_cmd(args)
    if args.cmd == "run-sim":
        return asyncio.run(_run_sim_cmd(args))
    return _compare_cmd(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
