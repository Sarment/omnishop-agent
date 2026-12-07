import asyncio
import json

from aiohttp.test_utils import TestClient, TestServer

from omnishop.runtime.agent_loop import Reply
from omnishop.server.sse_gateway import create_app


class _FakeSession:
    def __init__(self, session_id: str):
        self.session_id = session_id

    async def run_turn(self, message: str, *, route_tools=True, parallel_tools=True, on_event=None):
        if on_event is not None:
            await on_event({"type": "route", "data": {"groups": ["catalog"], "pruned_count": 12}})
            await on_event({"type": "tool_start", "data": {"tool": "search_catalog", "parallel": parallel_tools}})
            await on_event({"type": "tool_end", "data": {"tool": "search_catalog", "status": "ok", "latency_ms": 4.2}})
            await on_event({"type": "token", "data": {"text": "Found matching item."}})
            await on_event({"type": "reply", "data": {"status": "ok", "text": "Found matching item.", "citations": ["silver:B001:title"]}})
            await on_event({"type": "trace", "data": {"turn_total_ms": 18.5}})
        return Reply(
            "ok",
            "Found matching item.",
            ["silver:B001:title"],
            diagnostics={
                "trace_summary": {"turn_total_ms": 18.5},
                "route": {"groups": ["catalog"], "pruned_count": 12 if route_tools else 0},
            },
        )


def test_sse_gateway_health_chat_and_stream():
    async def _run():
        app = create_app(lambda sid: _FakeSession(sid), default_model_name="glm-5.3-flash")
        async with TestClient(TestServer(app)) as client:
            r_health = await client.get("/health")
            assert r_health.status == 200
            h_body = await r_health.json()
            assert h_body["status"] == "ok" and h_body["streaming"] is True

            r_bad = await client.post("/v1/chat", json={"message": "   "})
            assert r_bad.status == 400

            r_sync = await client.post("/v1/chat", json={"message": "Find a mug", "session_id": "s1"})
            assert r_sync.status == 200
            sync_body = await r_sync.json()
            assert sync_body["status"] == "ok"
            assert sync_body["citations"] == ["silver:B001:title"]
            assert sync_body["trace_summary"]["turn_total_ms"] == 18.5

            r_stream = await client.post("/v1/chat/stream", json={"message": "Find a mug", "session_id": "s1"})
            assert r_stream.status == 200
            assert r_stream.headers["Content-Type"].startswith("text/event-stream")
            raw_sse = await r_stream.text()
            events = []
            for block in raw_sse.strip().split("\n\n"):
                lines = block.splitlines()
                ev_type = lines[0].removeprefix("event: ").strip()
                ev_data = json.loads(lines[1].removeprefix("data: ").strip())
                events.append((ev_type, ev_data))
            assert [e[0] for e in events] == ["route", "tool_start", "tool_end", "token", "reply", "trace", "done"]
            assert events[-1][1]["status"] == "ok"

    asyncio.run(_run())
