"""Experiment 7: Live trade-off between Dynamic Tool Routing and Fixed-Tool Prefix Caching."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.async_model import OpenAICompatibleDecisionModel
from omnishop.agent.async_session import AsyncShoppingSession
from omnishop.agent.tools import AccessContext
from omnishop.eval_kit.__main__ import REVIEW_DATE, TZ, _db_snapshot, _load_assets
from omnishop.eval_kit.user_simulator import LLMUserSimulator, load_simulated_scenarios, run_simulated_scenario
from omnishop.retrieval.cross_encoder import load_default_reranker
from omnishop.runtime.env import read_env_value

SELECTED_SCENARIOS = (
    "sim-cat-04-typo-lens-cap",
    "sim-ord-03-year-correction-oem",
    "sim-as-01-return-full-confirm",
    "sim-pp-01-same-offer-protection",
    "sim-kn-02-hand-plane-guide",
    "sim-mem-03-cross-engine-bilingual",
)


async def _eval_mode(
    root: Path,
    *,
    mode_name: str,
    route_enabled: bool,
    scenarios: list[Any],
    assets: Any,
    user_sim: LLMUserSimulator,
    reranker: Any,
    api_key: str,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(3)
    rows: list[dict[str, Any]] = []

    async def _run_one(sc: Any) -> dict[str, Any]:
        async with sem:
            with TemporaryDirectory(prefix="omnishop-exp7-") as td:
                db_path = Path(td) / "after_sales.sqlite"
                prices = assets.contrast_prices if (sc.fixture == "offer_contrasts_v1") else assets.base_prices
                grant = sc.account is not None
                access = AccessContext(sc.account, assets.reference_at, TZ, grant, grant)
                after_sales = AfterSales(assets.orders, assets.policy, db_path, price_history=prices)
                model = OpenAICompatibleDecisionModel(
                    api_key,
                    model="glm-5.3-flash",
                    mode="function_calling",
                    stream=True,
                    reasoning_effort="low",
                    allow_parallel_tool_calls=True,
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
                    semantic_reranker=reranker,
                    enable_three_tier_memory=True,
                    prefix_cache_friendly=True,
                )
                try:
                    rec = await run_simulated_scenario(
                        sc,
                        sess,
                        user_sim,
                        db_snapshot_fn=lambda: _db_snapshot(db_path),
                        rates=assets.rates,
                        judge=None,
                        route_enabled=route_enabled,
                    )
                finally:
                    await model.close()
                row = rec.to_dict()
                row["config_name"] = mode_name
                return row

    rows = await asyncio.gather(*(_run_one(sc) for sc in scenarios))
    n = len(rows)
    passed = sum(1 for r in rows if r["grade"]["passed"])
    total_prompt = sum(int(r.get("prompt_tokens") or 0) for r in rows)
    total_cached = sum(int(r.get("cached_input_tokens") or 0) for r in rows)
    total_cost = sum(float(r.get("cost_cny") or 0.0) for r in rows)
    ttfts = [
        float(r.get("latency_breakdown_ms", {}).get("llm_ttft_ms"))
        for r in rows
        if r.get("latency_breakdown_ms", {}).get("llm_ttft_ms") is not None
    ]
    return {
        "mode": mode_name,
        "route_tools": route_enabled,
        "scenarios": n,
        "passed": passed,
        "pass_at_1": round(passed / n, 4) if n else 0.0,
        "tools_injected_avg": round(mean(float(r.get("tools_injected_avg") or 0.0) for r in rows), 2),
        "avg_prompt_tokens": round(total_prompt / n, 1) if n else 0.0,
        "avg_cached_input_tokens": round(total_cached / n, 1) if n else 0.0,
        "prefix_cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt else 0.0,
        "avg_ttft_ms": round(mean(ttfts), 1) if ttfts else 0.0,
        "avg_cost_cny": round(total_cost / n, 5) if n else 0.0,
        "cost_per_success_cny": round(total_cost / passed, 5) if passed else None,
        "per_case": [
            {
                "case_id": r["case_id"],
                "passed": r["grade"]["passed"],
                "prompt_tokens": r.get("prompt_tokens"),
                "cached_input_tokens": r.get("cached_input_tokens"),
                "tools_injected_avg": r.get("tools_injected_avg"),
                "cost_cny": r.get("cost_cny"),
            }
            for r in rows
        ],
    }


async def run_experiment(root: Path) -> dict[str, Any]:
    api_key = read_env_value(root / ".env", "GLM_API_KEY") or read_env_value(root / ".env", "LLM_API_KEY")
    if not api_key:
        raise RuntimeError("GLM_API_KEY or LLM_API_KEY is required in .env for exp7_prefix_cache_tradeoff")
    assets = _load_assets(root)
    all_scenarios = load_simulated_scenarios(root / "data/eval/simulated_commerce_scenarios_v1.json")
    scenarios = [sc for sc in all_scenarios if sc.scenario_id in SELECTED_SCENARIOS]
    reranker = load_default_reranker("minilm")
    user_sim = LLMUserSimulator.from_env(root, model="glm-5.3-flash")
    try:
        dynamic_res = await _eval_mode(
            root,
            mode_name="dynamic_tool_routing",
            route_enabled=True,
            scenarios=scenarios,
            assets=assets,
            user_sim=user_sim,
            reranker=reranker,
            api_key=api_key,
        )
        fixed_res = await _eval_mode(
            root,
            mode_name="fixed_full_tools_prefix",
            route_enabled=False,
            scenarios=scenarios,
            assets=assets,
            user_sim=user_sim,
            reranker=reranker,
            api_key=api_key,
        )
    finally:
        await user_sim.close()

    return {
        "schema": "omnishop-exp7-prefix-cache-tradeoff-v1",
        "scenarios": [sc.scenario_id for sc in scenarios],
        "dynamic_tool_routing": dynamic_res,
        "fixed_full_tools_prefix": fixed_res,
    }


def render_markdown(doc: dict[str, Any]) -> str:
    dyn = doc["dynamic_tool_routing"]
    fix = doc["fixed_full_tools_prefix"]
    lines = [
        "# 实验 7：动态工具裁剪 vs 固定全量工具列表（前缀缓存权衡对照）",
        "",
        f"> 测试样本：6 个覆盖导购、订单、售后、价保、知识与跨引擎记忆的多轮仿真场景（`glm-5.3-flash`），同一批三层记忆与静态系统前缀配置下，仅切换 `route_tools`。",
        "",
        "| 策略模式 | 平均注入工具数 | `pass@1` | 平均 Prompt Tokens | 平均缓存命中 Tokens | 前缀缓存命中率 | 首字延迟 (`TTFT`) | 单次成功成本 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **动态意图裁剪工具 (`route_tools=True`)** | {dyn['tools_injected_avg']:.1f} | {dyn['pass_at_1']*100:.1f}% | {dyn['avg_prompt_tokens']:.0f} | {dyn['avg_cached_input_tokens']:.0f} | {dyn['prefix_cache_hit_rate']*100:.1f}% | {dyn['avg_ttft_ms']:.0f} ms | ¥{dyn['cost_per_success_cny'] or 0:.5f} |",
        f"| **固定全量工具保前缀 (`route_tools=False`)** | {fix['tools_injected_avg']:.1f} | {fix['pass_at_1']*100:.1f}% | {fix['avg_prompt_tokens']:.0f} | {fix['avg_cached_input_tokens']:.0f} | {fix['prefix_cache_hit_rate']*100:.1f}% | {fix['avg_ttft_ms']:.0f} ms | ¥{fix['cost_per_success_cny'] or 0:.5f} |",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    doc = asyncio.run(run_experiment(root))
    out_dir = root / "benchmarks/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp7_prefix_cache_tradeoff.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_markdown(doc)
    (out_dir / "exp7_prefix_cache_tradeoff.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
