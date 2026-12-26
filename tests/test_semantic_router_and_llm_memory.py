"""Unit tests for hybrid semantic tool routing, incremental LLM memory summarization, and remote/local QwenQueryEncoder."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from zoneinfo import ZoneInfo

from omnishop.agent.async_session import AsyncShoppingSession, SQLiteSessionStore
from omnishop.agent.memory import ConversationSummary, UserMemoryStore
from omnishop.agent.tool_router import route_tools, route_tools_regex_legacy
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.agent.tools import AccessContext, Catalog, Orders
from omnishop.retrieval.qwen_query import QwenQueryEncoder


def test_semantic_router_handles_colloquial_implicit_queries_and_preserves_security():
    full_tools = TOOL_REGISTRY.discover(owner_id="u1", order_read_granted=True, follow_read_granted=True)
    anon_tools = TOOL_REGISTRY.discover(owner_id=None, order_read_granted=False, follow_read_granted=False)

    # Colloquial damaged-parcel queries without literal "order"/"return"/"退货" keywords
    zh_damaged = "上礼拜寄过来的包裹盒子瘪了，里头东西也裂了，怎么处理？"
    dec_zh = route_tools(zh_damaged, full_tools)
    assert not dec_zh.fallback_to_all
    assert "after_sales" in dec_zh.groups and "orders" in dec_zh.groups
    assert "check_after_sales" in dec_zh.selected_tools
    assert "search_orders" in dec_zh.selected_tools
    assert dec_zh.pruned_count >= 5

    en_damaged = "The parcel that arrived on Tuesday had a cracked lid and broken latch"
    dec_en = route_tools(en_damaged, full_tools)
    assert not dec_en.fallback_to_all
    assert "after_sales" in dec_en.groups and "orders" in dec_en.groups

    # Legacy regex router missed colloquial English damaged-parcel phrasing (had to fallback to all)
    legacy_en = route_tools_regex_legacy(en_damaged, full_tools)
    assert legacy_en.fallback_to_all

    # Colloquial subscription cutoff question -> knowledge tools
    sub_q = "下个月不想继续订那个月度礼盒了，扣费前几天停掉来得及？"
    dec_sub = route_tools(sub_q, full_tools)
    assert not dec_sub.fallback_to_all
    assert "search_buying_knowledge" in dec_sub.selected_tools

    # Hard state invariant: pending draft forces after_sales + orders even on short reply
    dec_state = route_tools("好的没问题", full_tools, waiting_drafts=1)
    assert "submit_after_sales" in dec_state.selected_tools
    assert "search_orders" in dec_state.selected_tools

    # Security invariant: anonymous caller never gets private tools even on high-confidence after-sales query
    dec_anon = route_tools(zh_damaged, anon_tools)
    assert set(dec_anon.selected_tools) <= set(anon_tools)
    assert "search_orders" not in dec_anon.selected_tools
    assert "draft_after_sales" not in dec_anon.selected_tools


class _MockSummarizerDecisionModel:
    def __init__(self):
        self.summary_Prompts: list[str] = []

    async def decide_async(self, policy, messages, *, tools=None, timeout=None, max_output_tokens=None, on_delta=None):
        return {"action": "reply", "status": "conversation", "text": "Noted your preferences.", "citations": []}

    async def complete_json_async(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 320, timeout: float = 20.0):
        self.summary_Prompts.append(user_prompt)
        return {
            "soft_constraints": [
                "recipient: elderly grandmother with arthritis, needs large physical knobs",
                "avoid_material: allergic to latex and wool",
                "noise: shared dorm < 30dB",
            ],
            "rejected_items": ["glossy blue plastic housing (shows fingerprints)"],
            "narrative_note": "Shopping for an easy-grip quiet appliance without latex components.",
            "durable_preferences": [
                {"namespace": "avoid_material", "mem_key": "allergies", "value": "latex and wool", "confidence": 0.92},
                {"namespace": "size_fit", "mem_key": "grip_ergonomics", "value": "large physical knobs", "confidence": 0.88},
            ],
        }


def test_incremental_llm_soft_constraint_summary_and_privacy_redaction(tmp_path):
    prod_path = tmp_path / "products_Electronics.jsonl"
    prod_path.write_text("", encoding="utf-8")
    orders_path = tmp_path / "orders.jsonl"
    orders_path.write_text("", encoding="utf-8")

    s_store = SQLiteSessionStore(tmp_path / "sess.sqlite")
    u_store = UserMemoryStore(tmp_path / "user_mem.sqlite")
    access = AccessContext("U-SOFT-1", datetime(2026, 12, 1, tzinfo=timezone.utc), ZoneInfo("UTC"), True, True)
    model = _MockSummarizerDecisionModel()

    async def _run():
        sess = AsyncShoppingSession(
            catalog=Catalog([prod_path], {}),
            orders=Orders(orders_path),
            access=access,
            model=model,
            session_id="soft-mem-sess",
            session_store=s_store,
            user_memory_store=u_store,
            recent_window=2,
            enable_llm_memory_summary=True,
        )
        # Turns 1 and 2 stay inside recent_window=2 -> 0 LLM summary calls
        await sess.run_turn("Buying for my grandmother with arthritis; allergic to latex. Ref MOCK-V3-USER-0001-ORD-00099.")
        await sess.run_turn("Skip glossy blue plastic housings please.")
        assert sess.summary.llm_summary_count == 0

        # Turn 3 evicts Turn 1 -> triggers incremental LLM summary + redacts raw order ID
        await sess.run_turn("Also keep noise under 30dB.")
        assert sess.summary.llm_summary_count == 1
        assert "MOCK-V3-USER-0001-ORD-00099" not in model.summary_Prompts[0]
        assert "[ORDER]" in model.summary_Prompts[0]
        assert any("arthritis" in s for s in sess.summary.soft_constraints)
        assert any("glossy blue" in r for r in sess.summary.rejected_items)

        block = sess.summary.to_context_block()
        assert block is not None
        assert "soft_constraints" in block["content"]
        assert "rejected_items" in block["content"]

        # Durable preferences persisted into UserMemoryStore
        active_prefs = {r["namespace"]: r["value"] for r in u_store.inspect_active("U-SOFT-1")}
        assert active_prefs["avoid_material"] == "latex and wool"
        assert active_prefs["size_fit"] == "large physical knobs"

        # Reload session from SQLite and verify LLM summary fields survived round-trip
        sess_reloaded = AsyncShoppingSession(
            catalog=Catalog([prod_path], {}),
            orders=Orders(orders_path),
            access=access,
            model=model,
            session_id="soft-mem-sess",
            session_store=s_store,
            user_memory_store=u_store,
            recent_window=2,
        )
        assert sess_reloaded.summary.llm_summary_count == 1
        assert sess_reloaded.summary.soft_constraints == sess.summary.soft_constraints
        assert sess_reloaded.summary.rejected_items == sess.summary.rejected_items

    asyncio.run(_run())


def test_qwen_query_encoder_from_env_and_lru_cache(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text("JUDGE_API_KEY=sk-test-siliconflow-key\n", encoding="utf-8")
    monkeypatch.delenv("EMBEDDING_DISABLED", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)

    enc = QwenQueryEncoder.from_env(tmp_path, cache_size=4)
    assert enc is not None
    assert enc.url == "https://api.siliconflow.cn/v1/embeddings"
    assert enc.model == "Qwen/Qwen3-Embedding-0.6B"

    calls = []

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"index": 0, "embedding": [1.0] + [0.0] * 1023}]}

    def _fake_post(url, **kwargs):
        calls.append((url, kwargs.get("headers", {})))
        return _Resp()

    monkeypatch.setattr("requests.post", _fake_post)
    v1 = enc.encode("  48mm   lens cap ")
    v2 = enc.encode("48mm lens cap")
    assert len(calls) == 1
    assert calls[0][1]["Authorization"] == "Bearer sk-test-siliconflow-key"
    assert float(v1[0]) == 1.0 and float(v2[0]) == 1.0
