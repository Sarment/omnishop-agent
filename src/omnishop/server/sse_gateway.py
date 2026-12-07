"""Async HTTP and Server-Sent Events (SSE) gateway built on aiohttp."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, defaultdict, deque
import hmac
import inspect
import json
import math
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from aiohttp import web

from omnishop.server.web_ui import render_chat_ui_html


def format_sse(event: str, data: dict[str, Any]) -> bytes:
    """Format one Server-Sent Events frame."""
    encoded = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {encoded}\n\n".encode("utf-8")


def _extract_bearer_token(request: web.Request) -> str | None:
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None
    token = header.removeprefix("Bearer ").strip()
    return token or None


def create_app(
    session_factory: Callable[..., Any],
    *,
    default_model_name: str = "glm-5.3-flash",
    auth_tokens: dict[str, str] | None = None,
    rate_limit_rpm: int | None = None,
    max_sessions: int = 256,
) -> web.Application:
    """Create an async aiohttp application exposing /health, /v1/chat, and /v1/chat/stream."""
    sessions: OrderedDict[tuple[str, str | None], Any] = OrderedDict()
    session_locks: dict[tuple[str, str | None], asyncio.Lock] = defaultdict(asyncio.Lock)
    rate_windows: dict[str, deque[float]] = defaultdict(deque)
    factory_accepts_owner = len(inspect.signature(session_factory).parameters) >= 2
    tokens = dict(auth_tokens) if auth_tokens else None

    def _authenticate(request: web.Request) -> tuple[str | None, web.Response | None]:
        if tokens is None:
            return None, None
        presented = _extract_bearer_token(request)
        if not presented:
            return None, web.json_response({"error": "unauthorized"}, status=401)
        for tok, owner_id in tokens.items():
            if hmac.compare_digest(presented, tok):
                return owner_id, None
        return None, web.json_response({"error": "unauthorized"}, status=401)

    def _check_rate_limit(request: web.Request, owner_id: str | None) -> web.Response | None:
        if rate_limit_rpm is None or rate_limit_rpm <= 0:
            return None
        key = owner_id or (request.remote or "anonymous")
        now = monotonic()
        window = rate_windows[key]
        cutoff = now - 60.0
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= rate_limit_rpm:
            retry_after = max(1, int(math.ceil(window[0] + 60.0 - now)))
            return web.json_response(
                {"error": "rate_limit_exceeded", "retry_after": retry_after},
                status=429,
                headers={"Retry-After": str(retry_after)},
            )
        window.append(now)
        return None

    async def _get_session(session_id: str, owner_id: str | None):
        cache_key = (session_id, owner_id)
        if cache_key in sessions:
            sessions.move_to_end(cache_key)
            return sessions[cache_key]
        created = session_factory(session_id, owner_id) if factory_accepts_owner else session_factory(session_id)
        if asyncio.iscoroutine(created):
            created = await created
        sessions[cache_key] = created
        while len(sessions) > max(1, max_sessions):
            sessions.popitem(last=False)
        return created

    async def health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "model": default_model_name,
                "streaming": True,
                "auth_enabled": tokens is not None,
                "rate_limit_rpm": rate_limit_rpm,
            }
        )

    async def _parse_body(request: web.Request) -> tuple[dict[str, Any] | None, web.Response | None]:
        try:
            payload = await request.json()
        except ValueError:
            return None, web.json_response({"error": "invalid_json"}, status=400)
        if not isinstance(payload, dict):
            return None, web.json_response({"error": "body_must_be_object"}, status=400)
        message = payload.get("message")
        if not isinstance(message, str) or not message.strip() or len(message) > 2000:
            return None, web.json_response({"error": "invalid_message"}, status=400)
        return payload, None

    async def chat_sync(request: web.Request) -> web.Response:
        owner_id, auth_err = _authenticate(request)
        if auth_err is not None:
            return auth_err
        rate_err = _check_rate_limit(request, owner_id)
        if rate_err is not None:
            return rate_err
        payload, err = await _parse_body(request)
        if err is not None:
            return err
        request_id = uuid4().hex
        session_id = str(payload.get("session_id") or uuid4().hex)
        route_flag = bool(payload.get("route_tools", True))
        parallel_flag = bool(payload.get("parallel_tools", True))

        async with session_locks[(session_id, owner_id)]:
            try:
                session = await _get_session(session_id, owner_id)
            except PermissionError:
                return web.json_response({"error": "session_forbidden"}, status=403)
            reply = await session.run_turn(
                payload["message"],
                route_tools=route_flag,
                parallel_tools=parallel_flag,
                on_event=None,
            )

        return web.json_response(
            {
                "request_id": request_id,
                "session_id": session_id,
                "status": reply.status,
                "text": reply.text,
                "citations": reply.citations,
                "trace_summary": reply.diagnostics.get("trace_summary"),
                "route": reply.diagnostics.get("route"),
            }
        )

    async def chat_stream(request: web.Request) -> web.StreamResponse:
        owner_id, auth_err = _authenticate(request)
        if auth_err is not None:
            return auth_err
        rate_err = _check_rate_limit(request, owner_id)
        if rate_err is not None:
            return rate_err
        payload, err = await _parse_body(request)
        if err is not None:
            return err
        request_id = uuid4().hex
        session_id = str(payload.get("session_id") or uuid4().hex)
        route_flag = bool(payload.get("route_tools", True))
        parallel_flag = bool(payload.get("parallel_tools", True))

        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-Id": request_id,
            },
        )
        await response.prepare(request)

        async def _emit(event: dict[str, Any]) -> None:
            await response.write(format_sse(event["type"], event["data"]))

        try:
            async with session_locks[(session_id, owner_id)]:
                session = await _get_session(session_id, owner_id)
                reply = await session.run_turn(
                    payload["message"],
                    route_tools=route_flag,
                    parallel_tools=parallel_flag,
                    on_event=_emit,
                )
            await response.write(
                format_sse(
                    "done",
                    {
                        "request_id": request_id,
                        "session_id": session_id,
                        "status": reply.status,
                    },
                )
            )
        except Exception as exc:
            await response.write(format_sse("error", {"error": type(exc).__name__, "message": str(exc)}))
            await response.write(format_sse("done", {"request_id": request_id, "status": "error"}))
        await response.write_eof()
        return response

    async def index(_request: web.Request) -> web.Response:
        return web.Response(
            text=render_chat_ui_html(
                default_model_name=default_model_name,
                auth_enabled=tokens is not None,
            ),
            content_type="text/html",
            charset="utf-8",
        )

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_post("/v1/chat", chat_sync)
    app.router.add_post("/v1/chat/stream", chat_stream)
    return app
