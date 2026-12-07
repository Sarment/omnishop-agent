import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from aiohttp.test_utils import TestClient, TestServer
import pytest

from omnishop.agent.async_session import AsyncShoppingSession, SQLiteSessionStore
from omnishop.agent.tools import AccessContext, Catalog, Orders
from omnishop.runtime.agent_loop import Reply
from omnishop.server.__main__ import build_gateway_app
from omnishop.server.sse_gateway import create_app


class _ScriptedTwoTurnModel:
    def __init__(self, turn_label: str = "Turn"):
        self.turn_label = turn_label
        self.seen_messages: list[list[dict]] = []

    async def decide_async(self, policy, messages, *, tools=None, timeout=None, max_output_tokens=None, on_delta=None):
        self.seen_messages.append(list(messages))
        last = messages[-1]
        if last.get("role") == "tool" and last.get("name") == "search_catalog":
            payload = json.loads(last["content"])
            refs = payload.get("evidence_refs", [])
            return {
                "action": "reply",
                "status": "ok",
                "text": f"{self.turn_label} acknowledged: Demo 48mm Lens Cap.",
                "citations": refs[:1],
            }
        return {
            "action": "tool",
            "name": "search_catalog",
            "arguments": {"domain": "Electronics", "query": "lens cap", "lexical_query": "lens cap"},
        }


def test_sqlite_session_store_and_async_session_multi_turn_history(tmp_path):
    prod_path = tmp_path / "products_Electronics.jsonl"
    prod_path.write_text(
        json.dumps(
            {
                "parent_asin": "B000000001",
                "source_domain": "Electronics",
                "catalog_scope": "primary_catalog",
                "title": "Demo 48mm Lens Cap",
                "store": "DemoStore",
                "category_path": ["Electronics", "Camera", "Lens Caps"],
                "features": ["Snap-on 48mm front cap"],
                "description": [],
                "attributes": [],
                "price": 9.99,
                "currency": "USD",
                "eligibility": {"retrieval_qa": True, "budget_recommendation": True},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    orders_path = tmp_path / "orders.jsonl"
    orders_path.write_text("", encoding="utf-8")

    store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
    access = AccessContext("USER-1", datetime(2026, 12, 1, tzinfo=timezone.utc), ZoneInfo("UTC"), True, True)
    catalog = Catalog([prod_path], {})
    orders = Orders(orders_path)

    async def _run():
        model1 = _ScriptedTwoTurnModel("FirstTurn")
        sess1 = AsyncShoppingSession(
            catalog=catalog,
            orders=orders,
            access=access,
            model=model1,
            session_id="sess-persist-1",
            session_store=store,
        )
        out1 = await sess1.run_turn("I need a lens cap under $15")
        assert out1.status == "ok"
        assert len(sess1.history) == 1

        # Simulate server restart: brand new AsyncShoppingSession with same session_id & owner restores Turn 1
        model2 = _ScriptedTwoTurnModel("SecondTurn")
        sess2 = AsyncShoppingSession(
            catalog=catalog,
            orders=orders,
            access=access,
            model=model2,
            session_id="sess-persist-1",
            session_store=store,
        )
        assert len(sess2.history) == 1
        out2 = await sess2.run_turn("Make it 48mm")
        assert out2.status == "ok"
        # Turn 2 saw Turn 1's user prompt + reply from persisted history!
        hist_contents = [m.get("content", "") for m in model2.seen_messages[0]]
        assert any("lens cap under $15" in c for c in hist_contents)
        assert any("FirstTurn acknowledged" in c for c in hist_contents)

    asyncio.run(_run())

    # Different owner trying to load same session_id is rejected
    with pytest.raises(PermissionError):
        store.load("sess-persist-1", "USER-2")


class _StubSession:
    def __init__(self, session_id: str, owner_id: str | None = None):
        self.session_id = session_id
        self.owner_id = owner_id

    async def run_turn(self, message: str, *, route_tools=True, parallel_tools=True, on_event=None):
        return Reply("ok", f"owner={self.owner_id} msg={message}", [])


def test_sse_gateway_bearer_auth_and_rate_limit():
    async def _run():
        app = create_app(
            lambda sid, owner=None: _StubSession(sid, owner),
            auth_tokens={"secret-tok-1": "USER-A"},
            rate_limit_rpm=2,
        )
        async with TestClient(TestServer(app)) as client:
            ui = await client.get("/")
            assert ui.status == 200
            ui_html = await ui.text()
            assert "/v1/chat/stream" in ui_html
            assert "OmniShop Agent Infra" in ui_html

            h = await client.get("/health")
            assert h.status == 200
            assert (await h.json())["auth_enabled"] is True

            # Missing or wrong Bearer token -> 401
            r_unauth = await client.post("/v1/chat", json={"message": "hi"})
            assert r_unauth.status == 401
            r_wrong = await client.post(
                "/v1/chat",
                headers={"Authorization": "Bearer wrong"},
                json={"message": "hi"},
            )
            assert r_wrong.status == 401

            # Valid requests within rate limit (rpm=2)
            headers = {"Authorization": "Bearer secret-tok-1"}
            r1 = await client.post("/v1/chat", headers=headers, json={"message": "one", "session_id": "s1"})
            assert r1.status == 200
            assert (await r1.json())["text"] == "owner=USER-A msg=one"

            r2 = await client.post("/v1/chat", headers=headers, json={"message": "two", "session_id": "s1"})
            assert r2.status == 200

            # 3rd request within minute -> 429 rate_limit_exceeded
            r3 = await client.post("/v1/chat", headers=headers, json={"message": "three", "session_id": "s1"})
            assert r3.status == 429
            assert "Retry-After" in r3.headers

    asyncio.run(_run())


def test_server_cli_build_gateway_app_smoke_mock(tmp_path):
    from types import SimpleNamespace

    demo_dir = tmp_path / "demo_data"
    (demo_dir / "products").mkdir(parents=True)
    (demo_dir / "indexes").mkdir(parents=True)
    prod = demo_dir / "products" / "products_Electronics.jsonl"
    prod.write_text(
        json.dumps(
            {
                "parent_asin": "B000000001",
                "source_domain": "Electronics",
                "catalog_scope": "primary_catalog",
                "title": "Demo 48mm Lens Cap",
                "store": "DemoStore",
                "category_path": ["Electronics", "Camera", "Lens Caps"],
                "features": ["Snap-on 48mm front cap"],
                "description": [],
                "attributes": [],
                "price": 9.99,
                "currency": "USD",
                "eligibility": {"retrieval_qa": True, "budget_recommendation": True},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    orders_p = demo_dir / "orders.jsonl"
    orders_p.write_text("", encoding="utf-8")
    (demo_dir / "commerce_policy.json").write_text(
        json.dumps({"reference_at": "2026-11-26T12:00:00+00:00", "currency": "USD"}), encoding="utf-8"
    )
    (demo_dir / "buying_guides.json").write_text("[]", encoding="utf-8")

    from hashlib import sha256
    from omnishop.retrieval.catalog_asin_index import build as build_asin
    from omnishop.retrieval.catalog_metadata_index import build as build_meta
    from omnishop.retrieval.order_index import build as build_orders

    build_orders(orders_p, demo_dir / "indexes" / "orders.sqlite")
    build_asin([prod], demo_dir / "indexes" / "catalog_asin.sqlite")
    build_meta([prod], demo_dir / "indexes" / "catalog_metadata.sqlite")

    args = SimpleNamespace(
        root=tmp_path,
        mode="demo",
        model="glm-5.3-flash",
        demo_user=None,
        session_db=tmp_path / "server_sessions.sqlite",
        after_sales_db=None,
        api_token="demo-secret",
        rate_limit_rpm=30,
        mock=True,
        no_reranker=True,
    )
    app = build_gateway_app(args)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            ui = await client.get("/")
            assert ui.status == 200
            ui_html = await ui.text()
            assert "/v1/chat/stream" in ui_html
            assert "OmniShop Agent Infra" in ui_html

            h = await client.get("/health")
            assert h.status == 200
            body = await h.json()
            assert body["auth_enabled"] is True and body["model"] == "mock-offline"
            r = await client.post(
                "/v1/chat/stream",
                headers={"Authorization": "Bearer demo-secret"},
                json={"message": "hello", "session_id": "cli-smoke"},
            )
            assert r.status == 200
            txt = await r.text()
            assert "event: done" in txt

    asyncio.run(_run())


def test_openai_compatible_model_env_and_backward_compat(tmp_path, monkeypatch):
    from omnishop.agent.async_model import AsyncGLMDecisionModel, OpenAICompatibleDecisionModel

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_API_KEY=sk-test-123\n"
        "LLM_BASE_URL=https://api.example.com/v1/chat/completions\n"
        "LLM_MODEL=deepseek-chat\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("GLM_API_KEY", raising=False)

    generic = OpenAICompatibleDecisionModel.from_env(env_file)
    assert generic.api_key == "sk-test-123"
    assert generic.base_url == "https://api.example.com/v1/chat/completions"
    assert generic.model == "deepseek-chat"
    assert generic.public_configuration()["adapter"] == "OpenAICompatibleDecisionModel"

    legacy = AsyncGLMDecisionModel("glm-key-456")
    assert isinstance(legacy, OpenAICompatibleDecisionModel)
    assert legacy.model == "glm-5.3-flash"
    assert legacy.public_configuration()["adapter"] == "AsyncGLMDecisionModel"

