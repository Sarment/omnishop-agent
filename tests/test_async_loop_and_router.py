import asyncio
import time

import pytest

from omnishop.agent.async_model import tool_declarations_to_openai_tools
from omnishop.agent.tool_router import compact_policy_for_tools, route_tools
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.runtime.async_loop import AsyncAgentLoop
from omnishop.runtime.execution import ExecutionLimits, TurnBudget
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.tool_registry import ToolRegistry, ToolSpec
from omnishop.runtime.tool_runner import ToolAttemptRunner
from omnishop.runtime.tracing import TraceCollector


def test_route_tools_bilingual_and_security_invariant():
    full_tools = TOOL_REGISTRY.discover(owner_id="u1", order_read_granted=True, follow_read_granted=True)
    anon_tools = TOOL_REGISTRY.discover(owner_id=None, order_read_granted=False, follow_read_granted=False)

    # 1. Catalog query prunes order/after-sales tools
    r1 = route_tools("Find a USB-C HDMI adapter under $20", full_tools)
    assert not r1.fallback_to_all
    assert "search_catalog" in r1.selected_tools
    assert "draft_after_sales" not in r1.selected_tools
    assert r1.pruned_count > 5

    # 2. Chinese after-sales query selects orders + after_sales
    r2 = route_tools("我想退货昨天收到的那笔订单", full_tools)
    assert "draft_after_sales" in r2.selected_tools
    assert "search_orders" in r2.selected_tools
    assert "search_catalog" not in r2.selected_tools

    # 3. Anonymous session asking about orders never receives private tools from router
    r3 = route_tools("Show my recent orders and refund status", anon_tools)
    assert set(r3.selected_tools) <= set(anon_tools)
    assert "search_orders" not in r3.selected_tools

    # 4. Ambiguous message falls back cleanly to all authorized tools
    r4 = route_tools("Can you help me out quickly?", full_tools)
    assert r4.fallback_to_all
    assert set(r4.selected_tools) == set(full_tools)

    # Compact policy shrinks when order/after_sales tools are pruned
    full_policy = compact_policy_for_tools(full_tools)
    cat_policy = compact_policy_for_tools(r1.selected_tools)
    assert len(cat_policy) < len(full_policy)

    # Native OpenAI tool schemas keep date-string `start` as string on order tools and integer on read_product_field
    schemas = {row["function"]["name"]: row["function"]["parameters"]["properties"] for row in tool_declarations_to_openai_tools(full_tools)}
    assert schemas["analyze_orders"]["start"]["type"] == "string"
    assert schemas["search_orders"]["start"]["type"] == "string"
    assert schemas["read_product_field"]["start"]["type"] == "integer"


def _parallel_test_tools():
    registry = ToolRegistry(
        [
            ToolSpec(
                "slow_read",
                "1.0.0",
                {"id": "item id"},
                ("id",),
                "public",
                "read",
                True,
                lambda a: isinstance(a, dict) and isinstance(a.get("id"), str),
            ),
            ToolSpec(
                "slow_write",
                "1.0.0",
                {"id": "item id"},
                ("id",),
                "owned_orders",
                "write",
                False,
                lambda a: isinstance(a, dict) and isinstance(a.get("id"), str),
            ),
        ]
    )

    def _read_handler(args):
        time.sleep(0.15)
        return {"status": "ok", "data": {"id": args["id"]}, "evidence_refs": [f"item:{args['id']}"]}

    def _write_handler(args):
        time.sleep(0.12)
        return {"status": "ok", "data": {"id": args["id"]}, "evidence_refs": [f"write:{args['id']}"]}

    executor = ToolExecutor(registry, {"slow_read": _read_handler, "slow_write": _write_handler})
    return registry, executor


class _AsyncScriptedModel:
    def __init__(self, *outcomes):
        self._outcomes = iter(outcomes)
        self.usage = {"requests": 0}
        self.last_request = {}

    async def decide_async(self, policy, messages, *, tools=None, timeout=30.0, max_output_tokens=2000, on_delta=None):
        self.usage["requests"] += 1
        item = next(self._outcomes)
        self.last_request = {"prompt_tokens": 20, "completion_tokens": 10, "ttft_ms": 12.5}
        if callable(on_delta) and item.get("action") == "reply":
            await on_delta(item["text"])
        return item


def _empty_frame():
    return {
        "policy": "Test policy.",
        "messages": [],
        "turn": [{"role": "user", "content": "Compare items"}],
        "available_refs": [],
        "refs": [],
        "trace": [],
        "seen": [],
        "memory": [],
        "step": 0,
    }


def test_async_loop_parallel_reads_and_serial_writes():
    async def _run():
        registry, executor = _parallel_test_tools()
        tools = executor.discover(owner_id="u1", order_read_granted=True)
        limits = ExecutionLimits()
        events_emitted = []

        # 2 read tools (0.15s each) must run concurrently in < 0.25s
        read_model = _AsyncScriptedModel(
            {
                "action": "tools",
                "calls": [
                    {"id": "c1", "name": "slow_read", "arguments": {"id": "A"}},
                    {"id": "c2", "name": "slow_read", "arguments": {"id": "B"}},
                ],
            },
            {"action": "reply", "status": "ok", "text": "Done", "citations": ["item:A", "item:B"]},
        )
        loop = AsyncAgentLoop(read_model, registry, ToolAttemptRunner(executor), limits, parallel_read_tools=True)
        t0 = time.perf_counter()
        reply = await loop.run_steps(
            _empty_frame(),
            budget=TurnBudget(limits),
            tools=tools,
            access_provider=lambda: {"owner_id": "u1", "order_read_granted": True, "follow_read_granted": False},
            model_calls=[],
            execution_events=[],
            on_event=events_emitted.append,
        )
        elapsed = time.perf_counter() - t0
        assert reply.status == "ok"
        assert reply.diagnostics["parallel_batches"] == 1
        assert elapsed < 0.26, f"Expected parallel reads under 0.26s, took {elapsed:.3f}s"
        assert any(ev["type"] == "reply" for ev in events_emitted)
        assert reply.diagnostics["trace_summary"]["llm_ttft_ms"] == 12.5

        # 2 write tools (0.12s each) must stay strictly sequential >= 0.23s
        write_model = _AsyncScriptedModel(
            {
                "action": "tools",
                "calls": [
                    {"id": "w1", "name": "slow_write", "arguments": {"id": "X"}},
                    {"id": "w2", "name": "slow_write", "arguments": {"id": "Y"}},
                ],
            },
            {"action": "reply", "status": "ok", "text": "Writes done", "citations": ["write:X", "write:Y"]},
        )
        write_loop = AsyncAgentLoop(write_model, registry, ToolAttemptRunner(executor), limits, parallel_read_tools=True)
        t1 = time.perf_counter()
        wreply = await write_loop.run_steps(
            _empty_frame(),
            budget=TurnBudget(limits),
            tools=tools,
            access_provider=lambda: {"owner_id": "u1", "order_read_granted": True, "follow_read_granted": False},
            model_calls=[],
            execution_events=[],
        )
        welapsed = time.perf_counter() - t1
        assert wreply.status == "ok"
        assert wreply.diagnostics["parallel_batches"] == 0
        assert welapsed >= 0.23, f"Expected serial writes >= 0.23s, took {welapsed:.3f}s"

    asyncio.run(_run())


def test_async_loop_routing_fallback_and_self_correction_toggle():
    async def _run():
        registry, executor = _parallel_test_tools()
        all_tools = executor.discover(owner_id="u1", order_read_granted=True)
        pruned_tools = {"slow_read": all_tools["slow_read"]}
        limits = ExecutionLimits()

        # Model calls slow_write which was pruned by router, but exists in fallback_tools -> expands & runs!
        model = _AsyncScriptedModel(
            {"action": "tool", "name": "slow_write", "arguments": {"id": "W1"}},
            {"action": "reply", "status": "ok", "text": "Missing citations", "citations": []},
            {"action": "reply", "status": "ok", "text": "Corrected", "citations": ["write:W1"]},
        )
        loop_on = AsyncAgentLoop(model, registry, ToolAttemptRunner(executor), limits, enable_self_correction=True)
        reply_on = await loop_on.run_steps(
            _empty_frame(),
            budget=TurnBudget(limits),
            tools=pruned_tools,
            fallback_tools=all_tools,
            access_provider=lambda: {"owner_id": "u1", "order_read_granted": True, "follow_read_granted": False},
            model_calls=[],
            execution_events=[],
        )
        assert reply_on.status == "ok"
        assert reply_on.diagnostics["routing_fallback_triggered"] is True

        # With enable_self_correction=False, missing citations returns invalid_model_decision immediately.
        model_off = _AsyncScriptedModel(
            {"action": "tool", "name": "slow_read", "arguments": {"id": "R1"}},
            {"action": "reply", "status": "ok", "text": "Missing citations", "citations": []},
        )
        loop_off = AsyncAgentLoop(model_off, registry, ToolAttemptRunner(executor), limits, enable_self_correction=False)
        reply_off = await loop_off.run_steps(
            _empty_frame(),
            budget=TurnBudget(limits),
            tools=all_tools,
            access_provider=lambda: {"owner_id": "u1", "order_read_granted": True, "follow_read_granted": False},
            model_calls=[],
            execution_events=[],
        )
        assert reply_off.status == "invalid_model_decision"

    asyncio.run(_run())


def test_trace_collector_otlp_export():
    tracer = TraceCollector()
    with tracer.span("turn"):
        with tracer.span("route"):
            pass
        with tracer.span("llm_call"):
            tracer.record_ttft(25.4)
        tracer.record_parallel_batch()
    summary = tracer.summary_ms()
    assert summary["llm_ttft_ms"] == 25.4
    assert summary["parallel_batches"] == 1
    assert summary["span_count"] == 3
    otlp = tracer.to_otlp_dict()
    spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert [s["name"] for s in spans] == ["turn", "route", "llm_call"]
