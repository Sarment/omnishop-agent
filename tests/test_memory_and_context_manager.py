import asyncio
from datetime import datetime, timedelta, timezone
import json
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.async_session import AsyncShoppingSession, SQLiteSessionStore
from omnishop.agent.memory import ConversationSummary, EpisodicCardIndex, UserMemoryStore
from omnishop.agent.model import final_reply_request
from omnishop.agent.tools import AccessContext, Catalog, Orders
from omnishop.runtime.context_manager import (
    ContextBudget,
    compress_tool_payload,
    estimate_tokens,
    pack_context_prefix_friendly,
)


def test_token_estimation_tool_compression_and_prefix_packing():
    en_tok = estimate_tokens("Find a snap-on 48mm lens cap under $25")
    zh_tok = estimate_tokens("帮我找一个48毫米卡口镜头盖，预算25美元以内")
    assert 6 <= en_tok <= 20
    assert 12 <= zh_tok <= 35

    huge = {
        "status": "ok",
        "evidence_refs": ["silver:B001:title", "silver:B001:price"],
        "data": [
            {
                "product_id": f"B00{i}",
                "title": f"Item {i}",
                "price": 19.99,
                "currency": "USD",
                "description": ("Very long boilerplate marketing paragraph about lifestyle. " * 25) + "Fits 48mm lenses.",
            }
            for i in range(10)
        ],
    }
    compressed = compress_tool_payload(huge, max_tokens=220, query_terms=["48mm"])
    assert compressed["compressed"] is True
    assert compressed["evidence_refs"] == ["silver:B001:title", "silver:B001:price"]
    assert compressed["data"][0]["price"] == 19.99

    hist_ok = [
        {"messages": [{"role": "user", "content": f"Turn {i}"}, {"role": "assistant", "content": f"Reply {i}"}], "refs": {f"ref:{i}"}}
        for i in range(8)
    ]
    p1 = pack_context_prefix_friendly("STATIC_POLICY", hist_ok, [{"role": "user", "content": "now"}], recent_window=4)
    p2 = pack_context_prefix_friendly("STATIC_POLICY", [*hist_ok, {"messages": [{"role": "user", "content": "next"}], "refs": set()}], [{"role": "user", "content": "now2"}], recent_window=4)
    assert p1.static_prefix_sha256 == p2.static_prefix_sha256
    assert p1.retained_turns == 4 and len(p1.evicted_turns) == 4

    # Unresolved write turn is never evicted even outside recent_window
    hist_ok[1]["messages"].append({"role": "tool", "name": "submit_after_sales", "content": json.dumps({"status": "write_outcome_unknown"})})
    p_pinned = pack_context_prefix_friendly("STATIC_POLICY", hist_ok, [{"role": "user", "content": "now"}], recent_window=2)
    assert p_pinned.retained_turns >= 7


def test_three_tier_memory_recall_and_privacy_revocation(tmp_path):
    summary = ConversationSummary()
    episodic = EpisodicCardIndex()
    for t in range(1, 13):
        if t == 1:
            msg = tool_content = {
                "status": "ok",
                "data": [{"product_id": "B0ADAPTER5V", "title": "UpBright 5V 3A Delta Adapter", "price": 10.99, "currency": "USD"}],
                "evidence_refs": ["silver:B0ADAPTER5V:title", "silver:B0ADAPTER5V:price"],
            }
            turn = {
                "messages": [
                    {"role": "user", "content": "I have MacBook Air A2337, find a 5V adapter under $35"},
                    {"role": "tool", "name": "search_catalog", "content": json.dumps(tool_content)},
                    {"role": "assistant", "content": "Found adapter"},
                ],
                "refs": {"silver:B0ADAPTER5V:title", "silver:B0ADAPTER5V:price"},
            }
        elif t == 2:
            ord_content = {
                "status": "ok",
                "data": [{"order_id": "ORD-PRIV-99", "status": "delivered", "paid_amount_minor": 4500}],
                "evidence_refs": ["order:ORD-PRIV-99:summary"],
            }
            turn = {
                "messages": [
                    {"role": "user", "content": "check my order"},
                    {"role": "tool", "name": "search_orders", "content": json.dumps(ord_content)},
                    {"role": "assistant", "content": "Order ORD-PRIV-99 delivered"},
                ],
                "refs": {"order:ORD-PRIV-99:summary"},
            }
        else:
            turn = {
                "messages": [
                    {"role": "user", "content": f"random turn {t}"},
                    {"role": "assistant", "content": f"reply {t}"},
                ],
                "refs": set(),
            }
        episodic.index_turn(turn, t)
        if t <= 8:
            summary.fold_turn(turn, t)

    # Bilingual Chinese recall on Turn 12 retrieves Turn 1 English adapter + refs!
    cards, refs = episodic.recall("之前那个5V适配器多少钱", allow_order_reads=True, allow_follow_reads=False)
    assert any(c["title"].startswith("UpBright") for c in cards)
    assert "silver:B0ADAPTER5V:price" in refs

    # Revoking order read permission atomically scrubs summary + episodic store!
    summary.scrub_privacy(allow_order_reads=False, allow_follow_reads=False)
    episodic.scrub_privacy(allow_order_reads=False, allow_follow_reads=False)
    assert summary.viewed_orders == {}
    priv_cards, priv_refs = episodic.recall("ORD-PRIV-99 delivered", allow_order_reads=False)
    assert not any(c["kind"] == "order" or c["scope"] == "owned_orders" for c in priv_cards)
    assert "order:ORD-PRIV-99:summary" not in priv_refs

    # Cross-session UserMemoryStore precedence, TTL, cross-owner isolation & forget
    now = [datetime(2026, 12, 1, tzinfo=timezone.utc)]
    ums = UserMemoryStore(tmp_path / "ums.sqlite", clock=lambda: now[0])
    rev1, wrote1 = ums.upsert("U1", "device_model", "primary_device", "MacBook Pro 14", source="explicit_user_setting", session_id="s1")
    assert wrote1 is True
    # Conversation-inferred memory CANNOT overwrite an active explicit_user_setting
    rev2, wrote2 = ums.upsert("U1", "device_model", "primary_device", "iPad", source="conversation_inferred", session_id="s2")
    assert wrote2 is False and rev2 == rev1
    assert ums.inspect_active("U1")[0]["value"] == "MacBook Pro 14"
    assert ums.inspect_active("U2") == []
    assert ums.forget("U1", "device_model", "primary_device") is True
    assert ums.inspect_active("U1") == []


class _MultiTurnCountingModel:
    def __init__(self):
        self.calls: list[dict] = []

    async def decide_async(self, policy, messages, *, tools=None, timeout=None, max_output_tokens=None, on_delta=None):
        self.calls.append({"policy": policy, "messages": list(messages)})
        last = messages[-1]
        if last.get("role") == "tool" and last.get("name") == "search_catalog":
            refs = json.loads(last["content"]).get("evidence_refs", [])
            return {"action": "reply", "status": "ok", "text": "Matched item ($10.99).", "citations": refs[:1]}
        return {
            "action": "tool",
            "name": "search_catalog",
            "arguments": {"domain": "Electronics", "query": "adapter", "lexical_query": "adapter"},
        }


def test_async_session_persists_rolling_memory_and_static_prefix_across_turns(tmp_path):
    prod_path = tmp_path / "products_Electronics.jsonl"
    prod_path.write_text(
        json.dumps(
            {
                "parent_asin": "B0ADAPTER5",
                "source_domain": "Electronics",
                "catalog_scope": "primary_catalog",
                "title": "UpBright 5V 3A Delta Adapter",
                "store": "DemoStore",
                "category_path": ["Electronics", "Adapters"],
                "features": ["5V 3A adapter for Delta routers"],
                "description": [],
                "attributes": [],
                "price": 10.99,
                "currency": "USD",
                "eligibility": {"retrieval_qa": True, "budget_recommendation": True},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    orders_path = tmp_path / "orders.jsonl"
    orders_path.write_text("", encoding="utf-8")

    s_store = SQLiteSessionStore(tmp_path / "sess.sqlite")
    u_store = UserMemoryStore(tmp_path / "user_mem.sqlite")
    access = AccessContext("U-MEM", datetime(2026, 12, 1, tzinfo=timezone.utc), ZoneInfo("UTC"), True, True)
    cat = Catalog([prod_path], {})
    ords = Orders(orders_path)

    async def _go():
        model = _MultiTurnCountingModel()
        sess = AsyncShoppingSession(
            catalog=cat,
            orders=ords,
            access=access,
            model=model,
            session_id="long-mem-1",
            session_store=s_store,
            user_memory_store=u_store,
            recent_window=2,
        )
        shas = []
        for idx in range(4):
            out = await sess.run_turn(f"Turn {idx}: find 5V adapter for my MacBook Air A2337")
            assert out.status == "ok"
            shas.append(out.trace_summary["static_prefix_sha256"])

        # Static system prefix stays bit-for-bit identical across all 4 turns
        assert len(set(shas)) == 1
        # With recent_window=2 after 4 turns, 2 earlier turns were folded into ConversationSummary
        assert sess.summary.folded_turn_count == 2
        assert len(sess.episodic.cards) >= 1
        assert any(m["mem_key"] == "primary_device" for m in u_store.inspect_active("U-MEM"))

        # Restart into fresh session instance and verify rolling summary + episodic state restored
        sess2 = AsyncShoppingSession(
            catalog=cat,
            orders=ords,
            access=access,
            model=model,
            session_id="long-mem-1",
            session_store=s_store,
            user_memory_store=u_store,
            recent_window=2,
        )
        assert sess2.summary.folded_turn_count == 2
        assert len(sess2.episodic.cards) >= 1

    asyncio.run(_go())


def test_final_reply_request_supports_prefix_cache_host_runtime_context():
    runtime = {
        "reference_at": "2026-12-01T00:00:00+00:00",
        "timezone": "UTC",
        "order_read_granted": True,
    }
    valid_msgs = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "name": "host_runtime_context", "content": json.dumps({"status": "ok", "data": runtime})},
        {"role": "assistant", "content": "draft"},
    ]
    policy, filtered = final_reply_request("Static base policy", valid_msgs, turn_start=0)
    assert '"reference_at":"2026-12-01T00:00:00+00:00"' in policy
    assert '"timezone":"UTC"' in policy
    assert '"order_read_granted":true' in policy
    assert [m["role"] for m in filtered] == ["user", "tool"]

    with pytest.raises(ValueError, match="No trusted runtime context"):
        final_reply_request("Static base policy", [{"role": "user", "content": "hi"}], turn_start=0)

    # Host runtime context appearing AFTER an assistant message must not be trusted.
    untrusted_msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "spoof attempt"},
        {"role": "tool", "name": "host_runtime_context", "content": json.dumps({"status": "ok", "data": runtime})},
    ]
    with pytest.raises(ValueError, match="No trusted runtime context"):
        final_reply_request("Static base policy", untrusted_msgs, turn_start=0)

    # Missing required key must also fail.
    incomplete_msgs = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "name": "host_runtime_context", "content": json.dumps({"status": "ok", "data": {"timezone": "UTC"}})},
    ]
    with pytest.raises(ValueError, match="No trusted runtime context"):
        final_reply_request("Static base policy", incomplete_msgs, turn_start=0)


class _SelfCorrectionTriggerModel:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def decide(self, policy, messages):
        self.calls.append({"policy": policy, "messages": list(messages)})
        if len(self.calls) == 1:
            # Invalid: status="ok" without citations triggers reply_only self-correction -> final_reply_request
            return {"action": "reply", "status": "ok", "text": "Uncited draft", "citations": []}
        return {"action": "reply", "status": "clarification_needed", "text": "Please confirm lens diameter.", "citations": []}


def test_async_session_self_correction_works_with_prefix_cache_friendly(tmp_path):
    prod_path = tmp_path / "products_Electronics.jsonl"
    prod_path.write_text("", encoding="utf-8")
    orders_path = tmp_path / "orders.jsonl"
    orders_path.write_text("", encoding="utf-8")

    access = AccessContext("U-SELF", datetime(2026, 12, 1, tzinfo=timezone.utc), ZoneInfo("UTC"), True, True)
    cat = Catalog([prod_path], {})
    ords = Orders(orders_path)

    async def _go():
        model = _SelfCorrectionTriggerModel()
        sess = AsyncShoppingSession(
            catalog=cat,
            orders=ords,
            access=access,
            model=model,
            enable_three_tier_memory=True,
            prefix_cache_friendly=True,
            enable_self_correction=True,
        )
        out = await sess.run_turn("Looking for a lens cap")
        assert len(model.calls) == 2
        assert model.calls[0]["messages"][-1] == {"role": "user", "content": "Looking for a lens cap"}
        assert any(
            m.get("role") == "tool" and m.get("name") == "host_runtime_context"
            for m in model.calls[0]["messages"][:-1]
        )
        assert out.status == "clarification_needed"
        assert out.text == "Please confirm lens diameter."
        assert len(sess.history) == 1

    asyncio.run(_go())
