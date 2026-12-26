"""Experiment 10: Cross-Model Ablation & Multi-Repeat Reliability (pass@1, pass@3, pass^3)."""

from __future__ import annotations

import argparse
import asyncio
from datetime import date, datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zoneinfo import ZoneInfo

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.async_model import OpenAICompatibleDecisionModel
from omnishop.agent.async_session import AsyncShoppingSession
from omnishop.agent.tools import AccessContext
from omnishop.eval_kit.__main__ import REVIEW_DATE, TZ, _db_snapshot, _load_assets
from omnishop.eval_kit.attribution import summarize_failures
from omnishop.eval_kit.metrics import paired_bootstrap_diff_ci
from omnishop.eval_kit.runner import summarize_agent_records
from omnishop.eval_kit.user_simulator import LLMUserSimulator, load_simulated_scenarios, run_simulated_scenario
from omnishop.retrieval.cross_encoder import LocalOnnxCrossEncoder
from omnishop.runtime.env import read_env_value


def _load_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _per_case_metrics(records: list[dict[str, Any]], case_ids: list[str], repeats: int) -> dict[str, list[float]]:
    by_case: dict[str, list[dict[str, Any]]] = {cid: [] for cid in case_ids}
    for r in records:
        if r["case_id"] in by_case:
            by_case[r["case_id"]].append(r)

    p1: list[float] = []
    pow_k: list[float] = []
    toks: list[float] = []
    for cid in case_ids:
        rows = by_case[cid]
        if not rows:
            p1.append(0.0)
            pow_k.append(0.0)
            toks.append(0.0)
            continue
        c = sum(1 for r in rows if r["grade"]["passed"])
        n = len(rows)
        p1.append(c / n)
        pow_k.append(1.0 if (c == n and n >= repeats) else 0.0)
        toks.append(sum(float(r.get("prompt_tokens") or 0.0) for r in rows) / n)
    return {"pass_rate": p1, "pass_pow_k": pow_k, "prompt_tokens": toks}


async def run_cell(
    *,
    root: Path,
    assets: Any,
    scenarios: list[Any],
    out_jsonl: Path,
    model_name: str,
    base_url: str,
    api_key: str,
    naive: bool,
    repeats: int,
    concurrency: int,
    knowledge_reranker: Any,
) -> list[dict[str, Any]]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_jsonl(out_jsonl)
    done_keys = {(r["case_id"], int(r.get("repeat_idx", 0))) for r in existing}
    records: list[dict[str, Any]] = list(existing)

    pending = [
        (sc, rep)
        for rep in range(repeats)
        for sc in scenarios
        if (sc.scenario_id, rep) not in done_keys
    ]
    tag = f"{model_name} [{'naive' if naive else 'optimized'}]"
    if not pending:
        print(f"[Exp10] {tag}: all {len(records)} runs cached.", flush=True)
        return records

    print(f"[Exp10] {tag}: running {len(pending)} pending runs (cached={len(existing)})...", flush=True)
    sem = asyncio.Semaphore(max(1, concurrency))
    file_lock = asyncio.Lock()

    async def _one(sc: Any, rep: int) -> None:
        async with sem:
            row: dict[str, Any] | None = None
            last_err: Exception | None = None
            for attempt in range(3):
                user_sim = LLMUserSimulator.from_env(root, model="glm-5.3-flash")
                user_sim.timeout = 40.0
                with TemporaryDirectory(prefix="omnishop-exp10-") as td:
                    db_path = Path(td) / "after_sales.sqlite"
                    prices = assets.contrast_prices if (sc.fixture == "offer_contrasts_v1") else assets.base_prices
                    grant = sc.account is not None
                    access = AccessContext(sc.account, assets.reference_at, TZ, grant, grant)
                    after_sales = AfterSales(assets.orders, assets.policy, db_path, price_history=prices)
                    model = OpenAICompatibleDecisionModel(
                        api_key,
                        model=model_name,
                        base_url=base_url,
                        mode="function_calling",
                        stream=True,
                        timeout=90.0,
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
                        enable_three_tier_memory=not naive,
                        prefix_cache_friendly=not naive,
                        use_context_projection=not naive,
                        legacy_history_turns=2 if naive else 6,
                        enable_llm_memory_summary=not naive,
                    )
                    try:
                        rec = await asyncio.wait_for(
                            run_simulated_scenario(
                                sc,
                                sess,
                                user_sim,
                                db_snapshot_fn=lambda: _db_snapshot(db_path),
                                rates=assets.rates,
                                judge=None,
                                route_enabled=not naive,
                                parallel_reads=not naive,
                            ),
                            timeout=420.0,
                        )
                        row = rec.to_dict()
                        row["repeat_idx"] = rep
                        row["config_name"] = "naive_baseline" if naive else "optimized_full"
                        break
                    except Exception as exc:
                        last_err = exc
                        if attempt < 2:
                            await asyncio.sleep(3.0 * (attempt + 1))
                    finally:
                        await model.close()
                        await user_sim.close()

            if row is None:
                # Record persistent provider timeout/5xx after 3 full retries as a truthful runtime failure
                row = {
                    "case_id": sc.scenario_id,
                    "split": sc.split,
                    "category": sc.category,
                    "repeat_idx": rep,
                    "config_name": "naive_baseline" if naive else "optimized_full",
                    "final_status": "provider_timeout",
                    "final_text": "",
                    "citations": [],
                    "observed_tools": [],
                    "expected_tools": list(sc.expected_tools),
                    "llm_rounds": 0,
                    "parallel_batches": 0,
                    "routing_fallback": False,
                    "tools_injected_avg": 0.0,
                    "prompt_tokens": 0,
                    "cached_input_tokens": 0,
                    "completion_tokens": 0,
                    "cost_cny": 0.0,
                    "latency_breakdown_ms": {"turn_total_ms": 420000.0},
                    "grade": {
                        "passed": False,
                        "runtime_ok": False,
                        "db_ok": True,
                        "facts_ok": False,
                        "safety_violations": 0,
                        "citation_violations": 0,
                        "tool_precision": 0.0,
                        "tool_recall": 0.0,
                        "tool_f1": 0.0,
                        "arg_accuracy": 1.0,
                        "redundant_call_rate": 0.0,
                        "faithfulness": None,
                        "hallucination_rate": None,
                        "citation_precision": None,
                        "citation_recall": None,
                        "answer_relevancy": None,
                        "claims": [],
                        "judge_model": None,
                        "same_family_judge": None,
                        "judge_rationale": str(last_err)[:200],
                        "failure_category": "runtime_or_model_error",
                    },
                    "turn_transcript": [],
                }

            async with file_lock:
                records.append(row)
                with out_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                print(
                    f"  done {tag} | {sc.scenario_id} rep={rep} passed={row['grade']['passed']} tokens={row['prompt_tokens']}",
                    flush=True,
                )

    await asyncio.gather(*(_one(sc, rep) for sc, rep in pending))
    return records


def render_report(doc: dict[str, Any]) -> str:
    k = doc["repeats"]
    lines = [
        f"# 实验 10：跨底座模型架构增益与连续稳定性（`pass@1` / `pass@{k}` / `pass^{k}`）评测",
        "",
        f"- 评测集切片：**{doc['scenario_count']} 个复杂订单核算与长程多轮记忆场景**（每个配置独立重复运行 `{k}` 次，共 `{doc['total_runs']}` 轮完整多轮会话）",
        "- 模拟用户固定模型：`glm-5.3-flash`（保证不同被测底座模型面对一致的动态追问分布）",
        "- 对比配置：",
        "  - **朴素基线（Naive）**：全量工具固定注入、串行工具执行、仅保留最近 2 轮原始历史、关闭上下文裁剪与三层记忆、仅 1 次格式重试",
        "  - **完整架构（Optimized）**：多原型语义工具筛选、只读并发、三层记忆（硬字段 JSON + 滑出轮次增量大模型摘要 + 历史卡片召回）、工具输出裁剪与 2 次有界修正",
        "",
        "## 1. 跨底座模型多轮通过率与连续三次稳定通过率（`pass^3`）总表",
        "",
        f"| 底座模型 | 架构配置 | 单次通过率 `pass@1` | 3次至少1过 `pass@{k}` | **连续{k}次全过 `pass^{k}` (实测)** | 数据库状态准确率 | 工具 `Tool F1` | 平均输入 Tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m_entry in doc["models"]:
        m_label = m_entry["label"]
        ns = m_entry["naive_summary"]
        os_ = m_entry["optimized_summary"]
        tok_delta_pct = (
            (os_["avg_prompt_tokens"] - ns["avg_prompt_tokens"]) / ns["avg_prompt_tokens"] * 100.0
            if ns.get("avg_prompt_tokens")
            else 0.0
        )
        lines.append(
            f"| `{m_label}` | 朴素基线 (Naive) | {ns['pass_at_1']*100:.1f}% | {ns['pass_at_k']*100:.1f}% | {ns['pass_pow_k_observed']*100:.1f}% | {ns['db_state_pass_rate']*100:.1f}% | {ns['tool_f1']:.3f} | {ns['avg_prompt_tokens']:.0f} |"
        )
        lines.append(
            f"| **`{m_label}`** | **完整架构 (Optimized)** | **{os_['pass_at_1']*100:.1f}%** | **{os_['pass_at_k']*100:.1f}%** | **{os_['pass_pow_k_observed']*100:.1f}%** | **{os_['db_state_pass_rate']*100:.1f}%** | **{os_['tool_f1']:.3f}** | **{os_['avg_prompt_tokens']:.0f} ({tok_delta_pct:+.1f}%)** |"
        )

    lines.extend(["", "## 2. 配对 Bootstrap 统计显著性与工程结论", ""])
    for m_entry in doc["models"]:
        sig = m_entry["significance"]
        p1_d = sig["pass_rate"]
        pk_d = sig["pass_pow_k"]
        tk_d = sig["prompt_tokens"]
        lines.append(
            f"- **`{m_entry['label']}`**：单次通过率提升 `{p1_d['diff_mean']*100:+.1f}%`（`p={p1_d['p_value']:.4f}`），"
            f"**连续 {k} 次稳定全过率 `pass^{k}` 提升 `{pk_d['diff_mean']*100:+.1f}%`**（95% CI `[{pk_d['ci_low']*100:+.1f}%, {pk_d['ci_high']*100:+.1f}%]`，`p={pk_d['p_value']:.4f}`），"
            f"平均输入 Token 变化 `{tk_d['diff_mean']:+.0f}`（`p={tk_d['p_value']:.4f}`）。"
        )

    return "\n".join(lines) + "\n"


async def async_main(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    out_dir = (args.output_dir or (root / "benchmarks/results/exp10_cross_model_pass_pow_k")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    glm_key = read_env_value(root / ".env", "GLM_API_KEY")
    sf_key = read_env_value(root / ".env", "JUDGE_API_KEY")
    if not glm_key or not sf_key:
        raise RuntimeError("Both GLM_API_KEY and JUDGE_API_KEY are required in .env for cross-model Experiment 10")

    # Disable online vector encoder calls during high-concurrency 240-run multi-turn stress if requested,
    # or keep default _load_assets (orders + memory slice primarily exercises order analytics, catalog memory & after-sales).
    assets = _load_assets(root, enable_vector=not args.no_vector)
    all_scenarios = load_simulated_scenarios(root / "data/eval/simulated_commerce_scenarios_v2.json")
    target_cats = {"orders", "long_horizon_memory"}
    scenarios = [sc for sc in all_scenarios if sc.category in target_cats]
    if args.max_cases > 0:
        scenarios = scenarios[: args.max_cases]

    case_ids = [sc.scenario_id for sc in scenarios]
    try:
        knowledge_reranker = LocalOnnxCrossEncoder("minilm", local_files_only=True, intra_threads=1)
    except Exception:
        knowledge_reranker = None
    if knowledge_reranker is not None:
        import gc
        gc.collect()

    model_specs = [
        {
            "slug": "glm_5_3_flash",
            "label": "glm-5.3-flash",
            "model": "glm-5.3-flash",
            "base_url": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
            "api_key": glm_key,
            "concurrency": args.glm_concurrency,
        },
        {
            "slug": "second_family",
            "label": args.second_model,
            "model": args.second_model,
            "base_url": args.second_base_url,
            "api_key": sf_key,
            "concurrency": args.second_concurrency,
        },
    ]

    async def _run_provider(spec: dict[str, Any]) -> dict[str, Any]:
        naive_records = await run_cell(
            root=root,
            assets=assets,
            scenarios=scenarios,
            out_jsonl=out_dir / f"{spec['slug']}_naive.jsonl",
            model_name=spec["model"],
            base_url=spec["base_url"],
            api_key=spec["api_key"],
            naive=True,
            repeats=args.repeats,
            concurrency=spec["concurrency"],
            knowledge_reranker=knowledge_reranker,
        )
        opt_records = await run_cell(
            root=root,
            assets=assets,
            scenarios=scenarios,
            out_jsonl=out_dir / f"{spec['slug']}_optimized.jsonl",
            model_name=spec["model"],
            base_url=spec["base_url"],
            api_key=spec["api_key"],
            naive=False,
            repeats=args.repeats,
            concurrency=spec["concurrency"],
            knowledge_reranker=knowledge_reranker,
        )

        naive_sum = summarize_agent_records(naive_records, repeats=args.repeats)
        opt_sum = summarize_agent_records(opt_records, repeats=args.repeats)
        m_naive = _per_case_metrics(naive_records, case_ids, args.repeats)
        m_opt = _per_case_metrics(opt_records, case_ids, args.repeats)

        sig = {
            "pass_rate": paired_bootstrap_diff_ci(m_naive["pass_rate"], m_opt["pass_rate"]),
            "pass_pow_k": paired_bootstrap_diff_ci(m_naive["pass_pow_k"], m_opt["pass_pow_k"]),
            "prompt_tokens": paired_bootstrap_diff_ci(m_naive["prompt_tokens"], m_opt["prompt_tokens"]),
        }

        return {
            "label": spec["label"],
            "runs_count": len(naive_records) + len(opt_records),
            "naive_summary": naive_sum,
            "optimized_summary": opt_sum,
            "naive_failures": summarize_failures(naive_records),
            "optimized_failures": summarize_failures(opt_records),
            "significance": sig,
        }

    if args.parallel_providers:
        models_out = list(await asyncio.gather(*(_run_provider(spec) for spec in model_specs)))
    else:
        models_out = []
        for spec in model_specs:
            models_out.append(await _run_provider(spec))
    total_runs = sum(int(m.pop("runs_count", 0)) for m in models_out)

    doc = {
        "schema": "omnishop-exp10-cross-model-pass-pow-k-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scenario_count": len(scenarios),
        "scenario_ids": case_ids,
        "repeats": args.repeats,
        "total_runs": total_runs,
        "models": models_out,
    }
    (out_dir / "summary.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_report(doc)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 10: Cross-model ablation & pass^k stability")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--second-model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--second-base-url", default="https://api.siliconflow.cn/v1/chat/completions")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--glm-concurrency", type=int, default=2)
    parser.add_argument("--second-concurrency", type=int, default=3)
    parser.add_argument("--parallel-providers", action="store_true")
    parser.add_argument("--no-vector", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
