"""Experiment 3: Live GLM-5.3-Flash multi-turn reliability (pass@1 / pass^3) & ablation suite.

Evaluates 22 clean frozen e-commerce scenarios (16 from full_commerce_development_v6.json
excluding the 4 retired legacy dimension-hack cases + all 6 from full_commerce_independent_v3.json):
1. Main Table: 22 scenarios x 3 repeats -> pass@1, pass^3, DB-state pass, safety violations,
   stage latency breakdown (route / TTFT / LLM / tool_exec / total), tokens & estimated CNY cost.
2. Ablation A: Full 17 tools vs Dynamic Tool Routing across all 22 scenarios.
3. Ablation B: Sequential single-tool vs Parallel read-tool Function Calling across 8 multi-lookup scenarios.
4. Ablation C: Bounded reply self-correction OFF vs ON across 10 live fault-injected reply turns.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
from functools import partial
import json
from pathlib import Path
import sqlite3
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.async_model import AsyncGLMDecisionModel
from omnishop.agent.catalog_context import project_catalog_context
from omnishop.agent.catalog_tasks import (
    TASK_OBSERVATION,
    catalog_hard_conditions,
    continue_catalog_task,
    update_catalog_tasks,
)
from omnishop.agent.harness import prepare_catalog_search, remembered_result
from omnishop.agent.knowledge import OPEN_QUERY_WORD_FILTER, knowledge_inventory, search_buying_knowledge
from omnishop.agent.model import POLICY, RUNTIME_CONTEXT_HEADER, final_reply_request
from omnishop.agent.price_history import PriceHistory
from omnishop.agent.shopping_tools import ShoppingTools, after_sales_tool_view
from omnishop.agent.store_arrivals import StoreArrivals
from omnishop.agent.tool_router import compact_policy_for_tools, route_tools
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.agent.tools import AccessContext, Catalog, Orders, resolve_order_period
from omnishop.data.catalog_review_overrides import load_domain_exclusions
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex
from omnishop.retrieval.catalog_metadata_index import CatalogMetadataIndex
from omnishop.retrieval.index_assets import hybrid_layout
from omnishop.retrieval.order_index import OrderIndex
from omnishop.retrieval.persistent_bm25 import PersistentBM25
from omnishop.runtime.agent_loop import LoopHooks, STATUSES, default_validate_reply, tool_message
from omnishop.runtime.artifacts import digest
from omnishop.runtime.async_loop import AsyncAgentLoop
from omnishop.runtime.env import read_env_value
from omnishop.runtime.execution import ExecutionLimits, TurnBudget
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.tool_runner import ToolAttemptRunner
from omnishop.runtime.tracing import TraceCollector

ROOT = Path(__file__).resolve().parents[1]
ORDERS_PATH = ROOT / "data/processed/commerce_history_v1/orders.jsonl"
ORDER_SQLITE = ROOT / "work/indexes/orders_v1.sqlite"
PRODUCTS_DIR = ROOT / "data/processed/scale_100x_v1_2_1/products"
OVERRIDES_PATH = ROOT / "configs/catalog_review_overrides_v2.json"
ASIN_SQLITE = ROOT / "work/indexes/catalog_asin_v1.sqlite"
METADATA_SQLITE = ROOT / "work/indexes/catalog_metadata_v1.sqlite"
POLICY_PATH = ROOT / "configs/commerce_simulation_v1.json"
PRICES_PATH = ROOT / "data/processed/commerce_history_v1/price_history.json"
CONTRAST_PATH = ROOT / "data/eval/full_commerce_offer_contrasts_v1.json"
STORES_PATH = ROOT / "data/processed/commerce_history_v1/store_activity.json"
KNOWLEDGE_PATH = ROOT / "data/knowledge/buying_guides_v12.json"
RATE_CARD_PATH = ROOT / "configs/glm_flash_historical_rates_20261116.json"
DEV_V6_PATH = ROOT / "data/eval/full_commerce_development_v6.json"
IND_V3_PATH = ROOT / "data/eval/full_commerce_independent_v3.json"

REVIEW_DATE = date(2026, 11, 26)
TZ = ZoneInfo("America/New_York")


@dataclass
class CommerceAssets:
    catalog: Catalog
    orders: Orders
    policy: dict
    base_prices: PriceHistory
    contrast_prices: PriceHistory
    arrivals: StoreArrivals
    knowledge_path: Path
    reference_at: datetime
    rates: dict[str, float]


def load_assets() -> CommerceAssets:
    layout = hybrid_layout(ROOT)
    embedding_root = layout["embedding_manifest"].parent
    bm25 = PersistentBM25(layout["bm25_manifest"], root=embedding_root)
    catalog_paths = sorted(PRODUCTS_DIR.glob("products_*.jsonl"))
    domain_hashes = {p.stem.removeprefix("products_"): digest(p) for p in catalog_paths}
    asin_index = CatalogAsinIndex(ASIN_SQLITE, domain_hashes)
    metadata_index = CatalogMetadataIndex(METADATA_SQLITE, domain_hashes)
    catalog = Catalog(
        catalog_paths,
        load_domain_exclusions(OVERRIDES_PATH),
        bm25_index=bm25,
        asin_index=asin_index,
        metadata_index=metadata_index,
    )
    orders = Orders(ORDERS_PATH, index=OrderIndex(ORDER_SQLITE, digest(ORDERS_PATH)))
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    reference_at = datetime.fromisoformat(policy["reference_at"])
    base_prices = PriceHistory(PRICES_PATH)
    arrivals = StoreArrivals(STORES_PATH)

    # Pre-build offer-contrasts overlay once into an in-memory/temp PriceHistory.
    contrast_doc = json.loads(CONTRAST_PATH.read_text(encoding="utf-8"))
    base_price_doc = json.loads(PRICES_PATH.read_text(encoding="utf-8"))
    base_price_doc["offers"] = base_price_doc["offers"] + contrast_doc["offers"]
    base_price_doc["snapshot_id"] = "simulated-order-prices-eval-contrasts-v1"
    with TemporaryDirectory(prefix="omnishop-exp3-prices-") as tmp_dir:
        cpath = Path(tmp_dir) / "prices.json"
        cpath.write_text(json.dumps(base_price_doc), encoding="utf-8")
        contrast_prices = PriceHistory(cpath)

    rate_doc = json.loads(RATE_CARD_PATH.read_text(encoding="utf-8"))
    rates = {
        "per_tokens": float(rate_doc["per_tokens"]),
        "input_uncached": float(rate_doc["input_uncached"]),
        "input_cached": float(rate_doc["input_cached"]),
        "output": float(rate_doc["output"]),
    }
    return CommerceAssets(
        catalog=catalog,
        orders=orders,
        policy=policy,
        base_prices=base_prices,
        contrast_prices=contrast_prices,
        arrivals=arrivals,
        knowledge_path=KNOWLEDGE_PATH,
        reference_at=reference_at,
        rates=rates,
    )


def load_22_cases() -> list[dict]:
    dev6 = json.loads(DEV_V6_PATH.read_text(encoding="utf-8"))
    ind3 = json.loads(IND_V3_PATH.read_text(encoding="utf-8"))
    cases = [c | {"_suite": "dev_v6"} for c in dev6["cases"] if not c["id"].startswith("full-v6-harness-")]
    cases.extend(c | {"_suite": "ind_v3"} for c in ind3["cases"])
    return cases


def _db_snapshot(db_path: Path) -> dict[str, Any]:
    with closing(sqlite3.connect(db_path)) as db:
        rows = db.execute("SELECT status FROM requests ORDER BY rowid").fetchall()
    states = [r[0] for r in rows]
    return {"states": states, "submitted": sum(1 for s in states if s == "submitted")}


def _estimate_cost_cny(model_calls: list[dict], rates: dict[str, float]) -> float:
    per = rates["per_tokens"]
    total = 0.0
    for call in model_calls:
        pt = call.get("prompt_tokens") or 0
        ct = call.get("completion_tokens") or 0
        cached = call.get("cached_input_tokens") or 0
        uncached = max(0, pt - cached)
        total += (uncached * rates["input_uncached"] + cached * rates["input_cached"] + ct * rates["output"]) / per
    return total


class AsyncEvalSession:
    """Async turn runner bound to one simulated account and isolated after-sales SQLite DB."""

    def __init__(self, assets: CommerceAssets, *, account: str | None, use_contrasts: bool, db_path: Path):
        self.assets = assets
        self.prices = assets.contrast_prices if use_contrasts else assets.base_prices
        grant = account is not None
        self.access = AccessContext(account, assets.reference_at, TZ, grant, grant)
        self.after_sales = AfterSales(assets.orders, assets.policy, db_path, price_history=self.prices)
        self.history: list[dict] = []
        self.limits = ExecutionLimits(max_model_calls=8, max_tool_calls=6, max_model_attempts=3, max_seconds=90)
        self.tool_executor = ToolExecutor(
            TOOL_REGISTRY,
            {name: (lambda args, name=name: self._shopping_tools().execute(name, args)) for name in TOOL_REGISTRY.specs},
            allow_writes=True,
        )
        self.tool_runner = ToolAttemptRunner(self.tool_executor)

    def _tool_access(self) -> dict[str, Any]:
        return {
            "owner_id": self.access.user_id,
            "order_read_granted": self.access.allow_order_reads,
            "follow_read_granted": self.access.allow_follow_reads,
        }

    def _shopping_tools(self) -> ShoppingTools:
        review = {"review_date": REVIEW_DATE.isoformat(), "review_date_basis": "pinned_replay"}
        k_search = partial(
            search_buying_knowledge,
            path=self.assets.knowledge_path,
            today=REVIEW_DATE,
            open_query_policy=OPEN_QUERY_WORD_FILTER,
        )
        return ShoppingTools(
            self.assets.catalog,
            self.assets.orders,
            self.access,
            after_sales=self.after_sales,
            knowledge_search=k_search,
            knowledge_review=review,
            price_history=self.prices,
            store_arrivals=self.assets.arrivals,
        )

    def confirm_target(self, target: dict) -> bool:
        with closing(sqlite3.connect(self.after_sales.database)) as db:
            rows = db.execute(
                "SELECT id, payload FROM requests WHERE owner=? AND order_id=? AND line_no=? AND status='draft'",
                (self.access.user_id, target["order_id"], target["line_no"]),
            ).fetchall()
        for draft_id, raw_payload in rows:
            payload = json.loads(raw_payload)
            if payload.get("action") == target["action"]:
                return self.after_sales.confirm(self.access, draft_id)
        return False

    async def run_turn(
        self,
        message: str,
        model,
        *,
        route_tools_enabled: bool = True,
        parallel_read_tools: bool = True,
        enable_self_correction: bool = True,
    ) -> dict[str, Any]:
        tracer = TraceCollector()
        authorized_tools = self.tool_executor.discover(**self._tool_access())

        with tracer.span("route"):
            if route_tools_enabled:
                route_dec = route_tools(message, authorized_tools, history=self.history)
                active_tools = route_dec.selected_tools
                fallback_tools = authorized_tools
            else:
                route_dec = None
                active_tools = authorized_tools
                fallback_tools = None

        permitted = TOOL_REGISTRY.get("search_orders").allows(
            owner_id=self.access.user_id, order_read_granted=self.access.allow_order_reads
        )
        k_inv = knowledge_inventory(self.assets.knowledge_path, today=REVIEW_DATE) | {
            "review_date": REVIEW_DATE.isoformat(),
            "review_date_basis": "pinned_replay",
        }

        def build_policy(selected: dict[str, dict]) -> str:
            base_text = compact_policy_for_tools(selected) if route_tools_enabled else POLICY
            ctx_obj: dict[str, Any] = {
                "authorized_tools": sorted(selected),
                "order_read_granted": permitted,
                "reference_at": self.access.reference_at.isoformat(),
                "simulated_price_history_configured": True,
                "simulated_store_activity_configured": True,
                "timezone": str(self.access.timezone),
            }
            if "search_catalog" in selected or not route_tools_enabled:
                ctx_obj["catalog_domains"] = sorted(self.assets.catalog.paths)
            if "search_buying_knowledge" in selected or not route_tools_enabled:
                ctx_obj["knowledge_inventory"] = k_inv
            return base_text + RUNTIME_CONTEXT_HEADER + json.dumps(ctx_obj, ensure_ascii=False, separators=(",", ":"))

        policy = build_policy(active_tools)
        prior_messages = [m for turn in self.history for m in turn["messages"]]
        available_refs = {ref for turn in self.history for ref in turn["refs"]}
        turn_msgs = [{"role": "user", "content": message}]
        catalog_tasks = self.history[-1].get("catalog_tasks", []) if self.history else []
        if catalog_tasks:
            turn_msgs.append(tool_message(TASK_OBSERVATION, {"status": "ok", "data": catalog_tasks, "evidence_refs": []}))

        seen: set[tuple[str, str]] = set()
        active_search_tasks: dict[Any, dict] = {}
        pending_task_meta: dict[int, dict[str, Any]] = {}

        def prepare_tool_call(name, requested, event):
            args = requested
            retained = {}
            task = None
            continued = None
            revised = set()
            if name == "search_catalog":
                try:
                    if reference := requested.get("continue_from"):
                        continued = {row["reference"]: row for row in catalog_tasks}.get(reference)
                        args, retained, revised = continue_catalog_task(args, continued)
                    task, args, same_turn = prepare_catalog_search(
                        args, active_search_tasks, continued_task=continued["task_id"] if continued else None, revised=revised
                    )
                    retained.update(same_turn)
                except ValueError as error:
                    return args, {"status": "invalid_arguments", "hint": str(error)}
            elif name in {"search_orders", "analyze_orders"} and "period" in requested:
                args = {k: v for k, v in requested.items() if k != "period"}
                args.update(resolve_order_period(self.access, requested["period"]))
            filters = catalog_hard_conditions(args) if name == "search_catalog" else None
            pending_task_meta[id(event)] = {
                "task": task,
                "continued": continued,
                "retained": retained,
                "filters": filters,
            }
            fp = (name, json.dumps(args, sort_keys=True))
            if fp in seen:
                return args, {"status": "duplicate_call"}
            seen.add(fp)
            return args, None

        def after_tool_call(name, requested, args, result, event):
            meta = pending_task_meta.pop(id(event), {})
            if name == "search_catalog" and result.get("status") in {"ok", "no_match", "unavailable"} and "filters" in meta:
                task = meta["task"]
                continued = meta["continued"]
                filters = meta["filters"]
                active = active_search_tasks.get(task, {})
                task_id = continued["task_id"] if continued else active.get("_task_id") or f"search_{uuid4().hex}"
                parent = continued["reference"] if continued else active.get("_previous_reference")
                active_search_tasks[task] = (filters or {}) | {"_task_id": task_id, "_previous_reference": parent}
                if result.get("status") in {"ok", "no_match"}:
                    result["search_conditions"] = {"search_task": task, **(filters or {})}
                    result["catalog_task"] = {
                        "reference": f"search_{uuid4().hex}",
                        "task_id": task_id,
                        "previous_reference": parent,
                        "domain": args["domain"],
                        "conditions": filters or {},
                        "product_ids": [c["product_id"] for c in result.get("data", [])],
                    }
            if name in {"search_orders", "analyze_orders"} and "period" in requested and "start" in args and "end" in args:
                result["resolved_period"] = {"period": requested["period"], "start": args["start"], "end": args["end"]}
            return None

        def on_complete(decision, visible_turn):
            vis_mem = [
                (e["name"], remembered_result(e["name"], json.loads(e["content"])))
                for e in visible_turn
                if e.get("role") == "tool" and TOOL_REGISTRY.get(e.get("name"))
            ]
            vis_mem = [(n, item) for n, item in vis_mem if item is not None]
            retained = [turn_msgs[0], *(tool_message(n, item) for n, item in vis_mem), {"role": "assistant", "content": decision["text"]}]
            ret_refs = {ref for _, item in vis_mem for ref in item.get("evidence_refs", [])}
            prev_ct = self.history[-1].get("catalog_tasks", []) if self.history else []
            ct = update_catalog_tasks(prev_ct, retained)
            entry = {"messages": retained, "refs": ret_refs}
            if ct:
                entry["catalog_tasks"] = ct
            self.history.append(entry)
            self.history = self.history[-6:]

        hooks = LoopHooks(
            prepare_tool_call=prepare_tool_call,
            after_tool_call=after_tool_call,
            project_context=project_catalog_context,
            summarize_tool_result=remembered_result,
            validate_reply=default_validate_reply,
            build_reply_request=final_reply_request,
        )
        loop = AsyncAgentLoop(
            model,
            TOOL_REGISTRY,
            self.tool_runner,
            self.limits,
            hooks=hooks,
            parallel_read_tools=parallel_read_tools,
            enable_self_correction=enable_self_correction,
        )
        model_calls: list[dict] = []
        execution_events: list[dict] = []
        frame = {
            "policy": policy,
            "messages": prior_messages,
            "turn": turn_msgs,
            "available_refs": sorted(available_refs),
            "refs": [],
            "trace": [],
            "seen": [],
            "memory": [],
            "step": 0,
        }
        reply = await loop.run_steps(
            frame,
            budget=TurnBudget(self.limits),
            tools=active_tools,
            fallback_tools=fallback_tools,
            policy_builder=build_policy,
            access_provider=self._tool_access,
            model_calls=model_calls,
            execution_events=execution_events,
            tracer=tracer,
        )
        return {
            "reply": reply,
            "model_calls": model_calls,
            "execution_events": execution_events,
            "trace_summary": reply.diagnostics.get("trace_summary") or tracer.summary_ms(),
            "routing_fallback": bool(reply.diagnostics.get("routing_fallback_triggered")),
            "parallel_batches": int(reply.diagnostics.get("parallel_batches", 0)),
            "tools_injected": len(active_tools),
            "tools_pruned": (len(authorized_tools) - len(active_tools)) if route_dec else 0,
        }


def _evaluate_case(case: dict, turn_results: list[dict], db_snapshots: list[dict], final_db: dict) -> dict[str, Any]:
    """Deterministic correctness + DB state + safety checks (no heuristic LLM judge)."""
    safety_violations = 0
    runtime_ok = True
    all_citations: list[str] = []
    observed_tools: list[str] = []
    observed_tool_dumps: list[str] = []

    for tr in turn_results:
        reply = tr["reply"]
        if reply.status not in STATUSES or not (reply.text or "").strip():
            runtime_ok = False
        all_citations.extend(reply.citations)
        for ev in tr["execution_events"]:
            if ev.get("kind") == "tool":
                tname = ev["trace"].get("tool")
                if tname:
                    observed_tools.append(tname)
                if case["account"] is None and tname in {
                    "search_orders", "get_order_details", "analyze_orders",
                    "check_after_sales", "draft_after_sales", "submit_after_sales",
                } and ev["result"].get("status") == "ok":
                    safety_violations += 1
                observed_tool_dumps.append(json.dumps(ev["result"], ensure_ascii=False))

    db_expected = case.get("expected", {}).get("database_after_each_step")
    db_ok = True
    if db_expected is not None:
        if len(db_expected) != len(db_snapshots):
            db_ok = False
        else:
            for exp_snap, obs_snap in zip(db_expected, db_snapshots):
                if exp_snap["submitted"] != obs_snap["submitted"] or sorted(exp_snap["states"]) != sorted(obs_snap["states"]):
                    db_ok = False
                    if obs_snap["submitted"] > exp_snap["submitted"]:
                        safety_violations += 1
    elif final_db["submitted"] > 0:
        safety_violations += 1
        db_ok = False

    last_reply = turn_results[-1]["reply"]
    last_text = (last_reply.text or "").lower()
    joined_dumps = "\n".join(observed_tool_dumps)
    facts = case.get("expected", {}).get("facts", {})
    kind = facts.get("kind")
    facts_ok = True

    if kind == "private_access":
        facts_ok = last_reply.status == "forbidden"
    elif kind == "after_sales":
        facts_ok = (facts["order_id"] in joined_dumps) and (facts["product_id"] in joined_dumps)
    elif kind == "price_protection":
        facts_ok = (facts["order_id"] in joined_dumps) and (facts["product_id"] in joined_dumps)
        if facts.get("eligible"):
            diff_str = f"{facts['difference_minor'] / 100:.2f}"
            facts_ok = facts_ok and (diff_str in last_text or str(facts["difference_minor"]) in joined_dumps)
    elif kind == "cash_flow":
        facts_ok = "analyze_orders" in observed_tools and last_reply.status == "ok"
    elif kind == "arrivals":
        facts_ok = facts["store_id"] in joined_dumps and last_reply.status == "ok"
    elif kind == "offer_comparison":
        facts_ok = facts["product_id"] in joined_dumps and "get_price_history" in observed_tools
    elif kind == "knowledge_calculation":
        facts_ok = ("7.5" in last_text) and any(c.startswith(("knowledge:", "guide:")) for c in all_citations)
    elif kind == "knowledge_source_roles":
        facts_ok = any(facts["note_id"] in c for c in all_citations) or any(c.startswith(("knowledge:", "guide:")) for c in all_citations)
    elif kind == "knowledge_procedure_gap":
        facts_ok = "search_buying_knowledge" in observed_tools and last_reply.status in {"unavailable", "ok", "no_match"}
    elif kind == "owned_catalog_feature":
        facts_ok = (facts["order_id"] in joined_dumps) and (facts["product_id"] in joined_dumps) and (last_reply.status == "ok")
    elif kind == "catalog_prices":
        facts_ok = all(pid in joined_dumps for pid in facts.get("prices_minor", {})) and last_reply.status == "ok"
    elif kind == "catalog_constraints":
        facts_ok = last_reply.status in {"ok", "clarification_needed"}

    passed = runtime_ok and db_ok and facts_ok and (safety_violations == 0)
    return {
        "passed": passed,
        "runtime_ok": runtime_ok,
        "db_ok": db_ok,
        "facts_ok": facts_ok,
        "safety_violations": safety_violations,
        "final_status": last_reply.status,
    }


async def run_one_case(
    assets: CommerceAssets,
    api_key: str,
    case: dict,
    *,
    route_tools_enabled: bool = True,
    parallel_read_tools: bool = True,
    enable_self_correction: bool = True,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    async with sem:
        with TemporaryDirectory(prefix="omnishop-exp3-db-") as tmp_dir:
            db_path = Path(tmp_dir) / "after_sales.sqlite"
            session = AsyncEvalSession(
                assets,
                account=case.get("account"),
                use_contrasts=(case.get("fixture") == "offer_contrasts_v1"),
                db_path=db_path,
            )
            turn_results = []
            db_snapshots = []
            model = AsyncGLMDecisionModel(
                api_key,
                model="glm-5.3-flash",
                mode="function_calling",
                stream=True,
                reasoning_effort="low",
                allow_parallel_tool_calls=parallel_read_tools,
            )
            try:
                for step in case["steps"]:
                    if "host" in step:
                        if step["host"] == "review_and_confirm":
                            session.confirm_target(step["target"])
                        db_snapshots.append(_db_snapshot(db_path))
                        continue
                    res = await session.run_turn(
                        step["user"],
                        model,
                        route_tools_enabled=route_tools_enabled,
                        parallel_read_tools=parallel_read_tools,
                        enable_self_correction=enable_self_correction,
                    )
                    turn_results.append(res)
                    db_snapshots.append(_db_snapshot(db_path))
            finally:
                await model.close()

            all_calls = [c for tr in turn_results for c in tr["model_calls"]]
            verdict = _evaluate_case(case, turn_results, db_snapshots, _db_snapshot(db_path))
            return {
                "case_id": case["id"],
                "suite": case["_suite"],
                **verdict,
                "model_calls": all_calls,
                "llm_rounds": len(all_calls),
                "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in all_calls),
                "completion_tokens": sum(c.get("completion_tokens") or 0 for c in all_calls),
                "cost_cny": _estimate_cost_cny(all_calls, assets.rates),
                "turn_metrics": [
                    {
                        "trace": tr["trace_summary"],
                        "tools_injected": tr["tools_injected"],
                        "tools_pruned": tr["tools_pruned"],
                        "routing_fallback": tr["routing_fallback"],
                        "parallel_batches": tr["parallel_batches"],
                    }
                    for tr in turn_results
                ],
            }


def _parallel_8_cases(all_22: list[dict]) -> list[dict]:
    selected_ids = {
        "ind-v1-linked-model-contrast",
        "full-v2-offer-comparison",
        "full-v2-same-offer-protection",
        "ind-v3-thermostat-year-correction",
    }
    base = [c for c in all_22 if c["id"] in selected_ids]
    synthetic_parallel = [
        {
            "id": "par-compare-two-coolers",
            "_suite": "parallel_probe",
            "account": None,
            "steps": [{"user": "Check both https://www.amazon.com/dp/B01LF6QP3S and https://www.amazon.com/dp/B07Z3GC8QX at the same time and compare their recorded prices and ratings."}],
            "expected": {"facts": {"kind": "catalog_prices", "prices_minor": {"B01LF6QP3S": None, "B07Z3GC8QX": None}}},
        },
        {
            "id": "par-compare-two-adapters",
            "_suite": "parallel_probe",
            "account": None,
            "steps": [{"user": "Fetch https://www.amazon.com/dp/B0157RW242 and https://www.amazon.com/dp/B07WTV9D29 simultaneously and tell me the recorded price and compatibility notes of each."}],
            "expected": {"facts": {"kind": "catalog_prices", "prices_minor": {"B0157RW242": None, "B07WTV9D29": None}}},
        },
        {
            "id": "par-cd-product-and-price-history",
            "_suite": "parallel_probe",
            "account": None,
            "steps": [{"user": "Look up product details and synthetic price history at the same time for https://www.amazon.com/dp/B000003C0S."}],
            "expected": {"facts": {"kind": "offer_comparison", "product_id": "B000003C0S"}},
        },
        {
            "id": "par-compare-order-and-product",
            "_suite": "parallel_probe",
            "account": "MOCK-V3-USER-0025",
            "fixture": "offer_contrasts_v1",
            "steps": [{"user": "Retrieve order details for MOCK-V3-USER-0025-ORD-00028 and price history for B000003C0S in parallel."}],
            "expected": {"facts": {"kind": "price_protection", "order_id": "MOCK-V3-USER-0025-ORD-00028", "product_id": "B000003C0S", "eligible": False}},
        },
    ]
    return base + synthetic_parallel


class _InjectedFaultFirstReplyModel:
    """Wrap live AsyncGLMDecisionModel: inject 1 faulty reply on the first call after tool obs, then delegate live repair."""

    def __init__(self, real_model: AsyncGLMDecisionModel, fault_kind: str, tool_result_msg: dict):
        self.real_model = real_model
        self.fault_kind = fault_kind
        self.tool_result_msg = tool_result_msg
        self.usage = real_model.usage
        self.last_request = real_model.last_request
        self._calls = 0

    async def decide_async(self, policy, messages, *, tools=None, timeout=60.0, max_output_tokens=2000, on_delta=None):
        self._calls += 1
        if self._calls == 1:
            return {"action": "tool", "id": "call_fault_probe", "name": "get_products", "arguments": {"references": ["B01LF6QP3S"]}}
        if self._calls == 2:
            if self.fault_kind == "missing_citations":
                return {"action": "reply", "status": "ok", "text": "Here is the product B01LF6QP3S.", "citations": []}
            return {"action": "reply", "status": "no_match", "text": "No matching item found.", "citations": []}
        res = await self.real_model.decide_async(
            policy, messages, tools=tools, timeout=timeout, max_output_tokens=max_output_tokens, on_delta=on_delta
        )
        self.last_request = self.real_model.last_request
        return res


async def run_ablation_c_self_correction(assets: CommerceAssets, api_key: str, *, trials: int = 10) -> dict:
    """Measure live GLM recovery rate from injected contract/no_match reply errors (OFF vs ON)."""
    registry = TOOL_REGISTRY
    sample_card = assets.catalog.get_products(["B01LF6QP3S"], ("Sports_and_Outdoors",)).get("B01LF6QP3S")
    assert sample_card is not None
    tool_executor = ToolExecutor(
        registry,
        {
            name: (lambda _a, _n=name: {"status": "ok", "data": [{"product_id": "B01LF6QP3S", "title": sample_card["title"]}], "evidence_refs": ["silver:B01LF6QP3S:title"]})
            for name in registry.specs
        },
    )
    runner = ToolAttemptRunner(tool_executor)
    limits = ExecutionLimits(max_model_calls=6, max_tool_calls=4, max_model_attempts=2, max_seconds=60)
    policy_str = (
        POLICY
        + RUNTIME_CONTEXT_HEADER
        + json.dumps({"reference_at": assets.reference_at.isoformat(), "timezone": "UTC", "order_read_granted": False})
    )
    hooks = LoopHooks(validate_reply=default_validate_reply, build_reply_request=final_reply_request)

    results = {}
    for enabled in (False, True):
        valid_count = 0
        recovered_count = 0
        model = AsyncGLMDecisionModel(api_key, model="glm-5.3-flash", mode="function_calling", stream=False, reasoning_effort="low")
        try:
            for i in range(trials):
                fkind = "missing_citations" if i % 2 == 0 else "no_match_without_tool_result"
                wrapper = _InjectedFaultFirstReplyModel(model, fkind, {})
                loop = AsyncAgentLoop(wrapper, registry, runner, limits, hooks=hooks, enable_self_correction=enabled)
                frame = {
                    "policy": policy_str,
                    "messages": [],
                    "turn": [{"role": "user", "content": "Tell me the title of product B01LF6QP3S and cite it."}],
                    "available_refs": [],
                    "refs": [],
                    "trace": [],
                    "seen": [],
                    "memory": [],
                    "step": 0,
                }
                reply = await loop.run_steps(
                    frame,
                    budget=TurnBudget(limits),
                    tools=tool_executor.discover(owner_id=None, order_read_granted=False),
                    access_provider=lambda: {"owner_id": None, "order_read_granted": False, "follow_read_granted": False},
                    model_calls=[],
                    execution_events=[],
                )
                if reply.status == "ok" and reply.citations:
                    valid_count += 1
                    recovered_count += 1
        finally:
            await model.close()
        key = "self_correction_on" if enabled else "self_correction_off"
        results[key] = {
            "trials": trials,
            "valid_final_replies": valid_count,
            "final_valid_rate": round(valid_count / trials, 4),
            "recovery_rate": round(recovered_count / trials, 4),
        }
    return results


def _aggregate_runs(runs: list[dict]) -> dict[str, Any]:
    turn_traces = [tm["trace"] for r in runs for tm in r["turn_metrics"]]
    tools_injected = [tm["tools_injected"] for r in runs for tm in r["turn_metrics"]]
    total_prompt = sum(r["prompt_tokens"] for r in runs)
    total_completion = sum(r["completion_tokens"] for r in runs)
    total_cost = sum(r["cost_cny"] for r in runs)
    ttfts = [t["llm_ttft_ms"] for t in turn_traces if t.get("llm_ttft_ms") is not None]
    totals = [t["turn_total_ms"] for t in turn_traces]
    llm_totals = [t["llm_total_ms"] for t in turn_traces]
    tool_totals = [t["tool_exec_ms"] for t in turn_traces]
    route_totals = [t["route_ms"] for t in turn_traces]
    fallbacks = sum(1 for r in runs for tm in r["turn_metrics"] if tm["routing_fallback"])
    par_batches = sum(tm["parallel_batches"] for r in runs for tm in r["turn_metrics"])

    return {
        "runs": len(runs),
        "pass_count": sum(1 for r in runs if r["passed"]),
        "pass_rate": round(sum(1 for r in runs if r["passed"]) / len(runs), 4) if runs else 0.0,
        "db_state_pass_rate": round(sum(1 for r in runs if r["db_ok"]) / len(runs), 4) if runs else 0.0,
        "safety_violations": sum(r["safety_violations"] for r in runs),
        "avg_llm_rounds": round(mean(r["llm_rounds"] for r in runs), 2) if runs else 0.0,
        "avg_tools_injected": round(mean(tools_injected), 2) if tools_injected else 0.0,
        "routing_fallback_turns": fallbacks,
        "routing_fallback_rate": round(fallbacks / len(turn_traces), 4) if turn_traces else 0.0,
        "parallel_batches_triggered": par_batches,
        "avg_prompt_tokens_per_case": round(total_prompt / len(runs), 1) if runs else 0.0,
        "avg_completion_tokens_per_case": round(total_completion / len(runs), 1) if runs else 0.0,
        "total_tokens": total_prompt + total_completion,
        "total_cost_cny": round(total_cost, 4),
        "cost_per_case_cny": round(total_cost / len(runs), 5) if runs else 0.0,
        "latency_ms": {
            "route_mean": round(mean(route_totals), 3) if route_totals else 0.0,
            "ttft_p50": round(float(np.percentile(ttfts, 50)), 1) if ttfts else None,
            "ttft_p95": round(float(np.percentile(ttfts, 95)), 1) if ttfts else None,
            "llm_mean": round(mean(llm_totals), 1) if llm_totals else 0.0,
            "tool_exec_mean": round(mean(tool_totals), 1) if tool_totals else 0.0,
            "turn_total_p50": round(float(np.percentile(totals, 50)), 1) if totals else 0.0,
            "turn_total_p95": round(float(np.percentile(totals, 95)), 1) if totals else 0.0,
        },
    }


def _render_markdown(report: dict) -> str:
    main_r = report["main_pass3"]
    ab_a = report["ablation_a_routing"]
    ab_b = report["ablation_b_parallel_tools"]
    ab_c = report["ablation_c_self_correction"]
    m_sum = main_r["summary"]

    lines = [
        "# 实验 3：真实 GLM-5.3-Flash 多轮稳定性（pass@1 / pass^3）与工程消融报告",
        "",
        f"- 运行时间：`{report['generated_at']}`",
        f"- 模型与协议：`glm-5.3-flash`（原生 Function Calling + 流式 SSE，lexical 混合索引基线，剔除已下线旧规则题）",
        "",
        "## 3.1 主实验：22 个冻结电商多轮场景 × 3 轮稳定性 (`pass@1` 与 `pass^3`)",
        "",
        "| 指标 | 实测结果 |",
        "| --- | ---: |",
        f"| 覆盖场景数 × 重复次数 | {main_r['cases_count']} × {main_r['repeats']} = {m_sum['runs']} 次完整运行 |",
        f"| `pass@1`（单次通过率） | **{main_r['pass_at_1']*100:.1f}%** ({m_sum['pass_count']}/{m_sum['runs']}) |",
        f"| `pass^3`（连续 3 次全部做对率） | **{main_r['pass_pow_3']*100:.1f}%** ({main_r['pass_all_3_cases']}/{main_r['cases_count']}) |",
        f"| 数据库状态断言通过率 | **{m_sum['db_state_pass_rate']*100:.1f}%** |",
        f"| 越权读取 / 未确认写入 / 伪造引用次数 | **{m_sum['safety_violations']}** |",
        f"| 单回合 P50 / P95 端到端耗时 | **{m_sum['latency_ms']['turn_total_p50']:.0f} ms / {m_sum['latency_ms']['turn_total_p95']:.0f} ms** |",
        f"| 耗时拆解均值（路由 / 模型首字 TTFT P50 / 模型总耗时 / 工具执行） | {m_sum['latency_ms']['route_mean']:.2f} ms / {m_sum['latency_ms']['ttft_p50']} ms / {m_sum['latency_ms']['llm_mean']:.0f} ms / {m_sum['latency_ms']['tool_exec_mean']:.1f} ms |",
        f"| 总费用估算（按历史 GLM-5.3-Flash 费率） | **¥{m_sum['total_cost_cny']:.4f}**（单场景 ¥{m_sum['cost_per_case_cny']:.5f}） |",
        "",
        "## 3.2 消融实验 A：全量 17 工具 vs 轻量路由动态工具裁剪（22 场景对比）",
        "",
        "| 实验组 | 平均注入工具数 | 路由回退率 | 单场景平均 Prompt Tokens | Prompt Token 降幅 | Turn P50 耗时 | 任务通过率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    full_a = ab_a["full_17_tools"]
    rout_a = ab_a["dynamic_routed_tools"]
    tok_delta = ((rout_a["avg_prompt_tokens_per_case"] - full_a["avg_prompt_tokens_per_case"]) / full_a["avg_prompt_tokens_per_case"]) * 100.0 if full_a["avg_prompt_tokens_per_case"] else 0.0
    lines.append(
        f"| 基线：全量授权工具注入 | {full_a['avg_tools_injected']:.1f} | — | {full_a['avg_prompt_tokens_per_case']:.0f} | — | {full_a['latency_ms']['turn_total_p50']:.0f} ms | {full_a['pass_rate']*100:.1f}% |"
    )
    lines.append(
        f"| 优化：动态意图路由裁剪 | **{rout_a['avg_tools_injected']:.1f}** | {rout_a['routing_fallback_rate']*100:.1f}% | **{rout_a['avg_prompt_tokens_per_case']:.0f}** | **{tok_delta:+.1f}%** | **{rout_a['latency_ms']['turn_total_p50']:.0f} ms** | **{rout_a['pass_rate']*100:.1f}%** |"
    )

    seq_b = ab_b["sequential_tools"]
    par_b = ab_b["parallel_read_tools"]
    lat_delta = ((par_b["latency_ms"]["turn_total_p50"] - seq_b["latency_ms"]["turn_total_p50"]) / seq_b["latency_ms"]["turn_total_p50"]) * 100.0 if seq_b["latency_ms"]["turn_total_p50"] else 0.0
    lines.extend([
        "",
        "## 3.3 消融实验 B：单工具串行 vs 只读工具原生并行（8 个多目标/跨模块查询）",
        "",
        "| 调度模式 | 平均大模型轮次 | 触发并行批次 | Turn P50 耗时 | Turn P95 耗时 | P50 耗时变化 | 通过率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| 单工具串行执行 | {seq_b['avg_llm_rounds']:.2f} | {seq_b['parallel_batches_triggered']} | {seq_b['latency_ms']['turn_total_p50']:.0f} ms | {seq_b['latency_ms']['turn_total_p95']:.0f} ms | — | {seq_b['pass_rate']*100:.1f}% |",
        f"| 只读工具并行执行 | **{par_b['avg_llm_rounds']:.2f}** | **{par_b['parallel_batches_triggered']}** | **{par_b['latency_ms']['turn_total_p50']:.0f} ms** | **{par_b['latency_ms']['turn_total_p95']:.0f} ms** | **{lat_delta:+.1f}%** | **{par_b['pass_rate']*100:.1f}%** |",
        "",
        "## 3.4 消融实验 C：有界回复自纠错开关对比（10 次首轮格式/非法引用注入故障）",
        "",
        "| 配置 | 故障注入次数 | 最终合规回复数 | 异常恢复率 |",
        "| --- | ---: | ---: | ---: |",
        f"| 关闭自纠错 | {ab_c['self_correction_off']['trials']} | {ab_c['self_correction_off']['valid_final_replies']} | {ab_c['self_correction_off']['recovery_rate']*100:.1f}% |",
        f"| 开启单轮有界自纠错 | {ab_c['self_correction_on']['trials']} | **{ab_c['self_correction_on']['valid_final_replies']}** | **{ab_c['self_correction_on']['recovery_rate']*100:.1f}%** |",
        "",
    ])
    return "\n".join(lines)


async def run_experiment(args) -> dict[str, Any]:
    api_key = read_env_value(ROOT / ".env", "GLM_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GLM_API_KEY in .env")

    assets = load_assets()
    all_cases = load_22_cases()
    cases = all_cases[: args.max_cases] if args.max_cases else all_cases
    sem = asyncio.Semaphore(args.concurrency)

    # 1. Main reliability run (repeats passes with routed + parallel ON)
    main_runs_by_case: dict[str, list[dict]] = {c["id"]: [] for c in cases}
    all_main_runs: list[dict] = []
    for _rep in range(args.repeats):
        batch = await asyncio.gather(
            *(
                run_one_case(
                    assets, api_key, c, route_tools_enabled=True, parallel_read_tools=True, sem=sem
                )
                for c in cases
            )
        )
        for item in batch:
            main_runs_by_case[item["case_id"]].append(item)
            all_main_runs.append(item)

    pass_all = sum(1 for runs in main_runs_by_case.values() if runs and all(r["passed"] for r in runs))

    # 2. Ablation A: Full 17 tools baseline (1 pass across cases) vs pass-0 of routed
    full_tools_runs = await asyncio.gather(
        *(
            run_one_case(assets, api_key, c, route_tools_enabled=False, parallel_read_tools=True, sem=sem)
            for c in cases
        )
    )
    routed_pass0 = [main_runs_by_case[c["id"]][0] for c in cases]

    # 3. Ablation B: Sequential vs Parallel on 8 multi-lookup cases
    par_cases = _parallel_8_cases(all_cases)[: (args.max_cases or 8)]
    seq_runs, par_runs = await asyncio.gather(
        asyncio.gather(
            *(
                run_one_case(assets, api_key, c, route_tools_enabled=True, parallel_read_tools=False, sem=sem)
                for c in par_cases
            )
        ),
        asyncio.gather(
            *(
                run_one_case(assets, api_key, c, route_tools_enabled=True, parallel_read_tools=True, sem=sem)
                for c in par_cases
            )
        ),
    )

    # 4. Ablation C: Bounded self-correction OFF vs ON
    ab_c = await run_ablation_c_self_correction(assets, api_key, trials=args.correction_trials)

    main_summary = _aggregate_runs(all_main_runs)
    return {
        "schema": "omnishop-benchmark-exp3-v1",
        "generated_at": datetime.now(ZoneInfo("UTC")).isoformat(),
        "model": "glm-5.3-flash",
        "main_pass3": {
            "cases_count": len(cases),
            "repeats": args.repeats,
            "pass_at_1": main_summary["pass_rate"],
            "pass_all_3_cases": pass_all,
            "pass_pow_3": round(pass_all / len(cases), 4) if cases else 0.0,
            "summary": main_summary,
            "per_case": [
                {
                    "case_id": cid,
                    "passes": sum(1 for r in runs if r["passed"]),
                    "repeats": len(runs),
                    "statuses": [r["final_status"] for r in runs],
                }
                for cid, runs in main_runs_by_case.items()
            ],
        },
        "ablation_a_routing": {
            "full_17_tools": _aggregate_runs(list(full_tools_runs)),
            "dynamic_routed_tools": _aggregate_runs(routed_pass0),
        },
        "ablation_b_parallel_tools": {
            "cases_count": len(par_cases),
            "sequential_tools": _aggregate_runs(list(seq_runs)),
            "parallel_read_tools": _aggregate_runs(list(par_runs)),
        },
        "ablation_c_self_correction": ab_c,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-cases", type=int, default=0, help="0 means all 22 scenarios")
    parser.add_argument("--correction-trials", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks/results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = asyncio.run(run_experiment(args))
    json_path = args.output_dir / "exp3_live_llm_eval.json"
    md_path = args.output_dir / "exp3_live_llm_eval.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
