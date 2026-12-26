"""Async GLM chat-completion adapter with native Function Calling and SSE streaming."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Any, Awaitable, Callable

import httpx

from omnishop.runtime.env import read_env_value

_INT_FIELDS = {"budget_minor", "limit", "offset", "line_no", "max_chars", "series_limit"}
_BOOL_FIELDS = {"budget_inclusive", "oldest_first"}
_LIST_FIELDS = {"references", "required_phrases", "offered_item_phrases", "evidence_topics", "statuses", "category_path"}


def _field_schema(name: str, description: str, *, tool_name: str = "") -> dict[str, Any]:
    if name in _INT_FIELDS or (name == "start" and tool_name == "read_product_field"):
        return {"type": "integer", "description": description}
    if name in _BOOL_FIELDS:
        return {"type": "boolean", "description": description}
    if name in _LIST_FIELDS:
        return {"type": "array", "items": {"type": "string"}, "description": description}
    if name == "period":
        return {"description": description}
    return {"type": "string", "description": description}


def tool_declarations_to_openai_tools(tools: dict[str, dict]) -> list[dict[str, Any]]:
    """Convert host ToolSpec declarations into OpenAI/GLM function-calling schemas."""
    specs = []
    for name, decl in sorted(tools.items()):
        properties = {
            arg_name: _field_schema(arg_name, arg_desc, tool_name=name)
            for arg_name, arg_desc in decl.get("arguments", {}).items()
        }
        specs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} (effect={decl.get('effect', 'read')}, scope={decl.get('access_scope', 'public')})",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(decl.get("required", ())),
                },
            },
        })
    return specs


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def _extract_reply_json(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    fence = _JSON_FENCE_RE.search(stripped)
    if fence:
        candidates.insert(0, fence.group(1))
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(obj, dict) and {"status", "text", "citations"} <= obj.keys():
            citations = obj.get("citations", [])
            if isinstance(citations, list):
                return {
                    "action": "reply",
                    "status": str(obj["status"]),
                    "text": str(obj["text"]),
                    "citations": [str(c) for c in citations if isinstance(c, str)],
                }
    return None


DEFAULT_GLM_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
DEFAULT_GLM_MODEL = "glm-5.3-flash"


class OpenAICompatibleDecisionModel:
    """Async OpenAI-compatible chat-completion client (DeepSeek, Qwen, OpenAI, vLLM, GLM) with native Function Calling and SSE streaming."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_GLM_MODEL,
        base_url: str = DEFAULT_GLM_BASE_URL,
        timeout: float = 60.0,
        mode: str = "function_calling",
        stream: bool = True,
        reasoning_effort: str | None = "low",
        allow_parallel_tool_calls: bool = True,
    ):
        if not api_key.strip():
            raise ValueError("api_key must not be empty")
        if mode not in {"function_calling", "json_action"}:
            raise ValueError(f"Unsupported {type(self).__name__} mode")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.mode = mode
        self.stream = stream
        self.reasoning_effort = reasoning_effort
        self.allow_parallel_tool_calls = allow_parallel_tool_calls
        self.last_request: dict[str, Any] = {}
        self.usage: dict[str, int] = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "requests_with_incomplete_usage": 0,
        }
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_env(
        cls,
        env_path: Path | None = None,
        *,
        model: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> OpenAICompatibleDecisionModel:
        """Instantiate from LLM_API_KEY/LLM_BASE_URL/LLM_MODEL or fallback GLM_API_KEY."""
        def _env(name: str) -> str | None:
            return os.environ.get(name) or (read_env_value(env_path, name) if env_path is not None else None)

        api_key = _env("LLM_API_KEY") or _env("GLM_API_KEY")
        if not api_key:
            raise RuntimeError("Set LLM_API_KEY or GLM_API_KEY in environment or .env")
        resolved_model = model or _env("LLM_MODEL") or DEFAULT_GLM_MODEL
        resolved_url = base_url or _env("LLM_BASE_URL") or DEFAULT_GLM_BASE_URL
        return cls(api_key, model=resolved_model, base_url=resolved_url, **kwargs)

    def public_configuration(self) -> dict[str, Any]:
        return {
            "adapter": type(self).__name__,
            "model": self.model,
            "mode": self.mode,
            "stream": self.stream,
            "reasoning_effort": self.reasoning_effort,
            "endpoint_sha256": sha256(self.base_url.encode()).hexdigest(),
            "transport_timeout": self.timeout,
        }


    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout))
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> AsyncGLMDecisionModel:
        return self

    async def __aexit__(self, *args) -> None:
        await self.close()

    def _build_messages(self, policy: str, messages: list[dict]) -> list[dict]:
        # Remove the legacy single-action JSON instruction lines when native tools are active.
        if self.mode == "function_calling":
            fc_system = (
                policy
                + "\n\n[Execution Mode: Native Tool Calling + Structured Reply]\n"
                + "Call listed function tools directly via native tool_calls. "
                + (
                    "When multiple independent read-only lookups are needed, emit multiple tool_calls in one turn."
                    if self.allow_parallel_tool_calls
                    else "Call at most one tool per turn."
                )
                + "\nWhen you have enough evidence (or when no tools are provided), do NOT call tools; "
                + 'return strictly one JSON object: {"status":"ok|conversation|clarification_needed|no_match|forbidden|unavailable","text":"...","citations":[...]}. '
                + "Copy evidence_refs verbatim into citations."
            )
            return [{"role": "system", "content": fc_system}, *messages]
        return [{"role": "system", "content": policy}, *messages]

    async def decide_async(
        self,
        policy: str,
        messages: list[dict],
        *,
        tools: dict[str, dict] | None = None,
        timeout: float = 60.0,
        max_output_tokens: int = 2000,
        on_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(policy, messages),
            "temperature": 0.1,
            "top_p": 0.8,
            "max_tokens": max_output_tokens,
            "stream": self.stream,
        }
        is_glm = "bigmodel.cn" in self.base_url.lower() or self.model.lower().startswith("glm")
        if self.reasoning_effort is not None and is_glm:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.stream and not is_glm:
            payload["stream_options"] = {"include_usage": True}

        if self.mode == "function_calling" and tools:
            payload["tools"] = tool_declarations_to_openai_tools(tools)
            payload["tool_choice"] = "auto"
        else:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self.usage["requests"] += 1
        self.usage["requests_with_incomplete_usage"] += 1
        self.last_request = {}

        client = self._get_client()
        started = perf_counter()
        req_timeout = min(self.timeout, timeout)

        content_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, Any]] = {}
        finish_reason = None
        usage: dict[str, Any] = {}
        ttft_ms: float | None = None

        try:
            if self.stream:
                async with client.stream(
                    "POST", self.base_url, headers=headers, json=payload, timeout=req_timeout
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        chunk = json.loads(line[6:])
                        if isinstance(chunk.get("usage"), dict):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
                        delta = c0.get("delta") or {}
                        if piece := delta.get("content"):
                            if ttft_ms is None:
                                ttft_ms = (perf_counter() - started) * 1000.0
                            content_parts.append(piece)
                            if on_delta is not None:
                                await on_delta(piece)
                        if tc_deltas := delta.get("tool_calls"):
                            if ttft_ms is None:
                                ttft_ms = (perf_counter() - started) * 1000.0
                            for tc in tc_deltas:
                                idx = int(tc.get("index", 0))
                                slot = tool_call_acc.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                                if tc.get("id"):
                                    slot["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    slot["name"] += fn["name"]
                                if fn.get("arguments"):
                                    slot["arguments"] += fn["arguments"]
            else:
                response = await client.post(self.base_url, headers=headers, json=payload, timeout=req_timeout)
                response.raise_for_status()
                body = response.json()
                ttft_ms = (perf_counter() - started) * 1000.0
                usage = body.get("usage") or {}
                c0 = body["choices"][0]
                finish_reason = c0.get("finish_reason")
                msg = c0["message"]
                if msg.get("content"):
                    content_parts.append(msg["content"])
                for idx, tc in enumerate(msg.get("tool_calls") or []):
                    fn = tc.get("function") or {}
                    tool_call_acc[idx] = {
                        "id": tc.get("id"),
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", "{}"),
                    }
        finally:
            self.last_request["seconds"] = perf_counter() - started
            if ttft_ms is not None:
                self.last_request["ttft_ms"] = round(ttft_ms, 2)

        self._record_usage(usage, finish_reason)

        if tool_call_acc:
            calls = []
            for idx in sorted(tool_call_acc):
                slot = tool_call_acc[idx]
                raw_args = slot["arguments"].strip() or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except ValueError as err:
                    raise ValueError(f"Invalid JSON tool arguments from model: {raw_args[:120]}") from err
                calls.append({
                    "id": slot["id"] or f"call_{idx}",
                    "name": slot["name"],
                    "arguments": parsed_args,
                })
            if len(calls) == 1 and not self.allow_parallel_tool_calls:
                c0 = calls[0]
                return {"action": "tool", "id": c0["id"], "name": c0["name"], "arguments": c0["arguments"]}
            if len(calls) == 1:
                c0 = calls[0]
                return {"action": "tool", "id": c0["id"], "name": c0["name"], "arguments": c0["arguments"]}
            return {
                "action": "tools",
                "calls": calls,
                "assistant_content": "".join(content_parts),
            }

        raw_text = "".join(content_parts)
        parsed = _extract_reply_json(raw_text)
        if parsed is not None:
            return parsed

        # If json_action mode returned {"action": "tool", ...}
        try:
            raw_obj = json.loads(raw_text)
        except ValueError as error:
            if self.mode == "function_calling" and raw_text.strip():
                # Native tool-calling models occasionally emit plain-text final answers when tools are listed;
                # hand it back as an uncited draft so AsyncAgentLoop's reply_only JSON formatter repairs it cleanly.
                return {"action": "reply", "status": "ok", "text": raw_text.strip(), "citations": []}
            raise ValueError(f"Model did not return valid reply JSON or tool calls: {raw_text[:200]}") from error
        if not isinstance(raw_obj, dict):
            raise ValueError("Model JSON must be an object")
        return raw_obj

    def _record_usage(self, usage: dict[str, Any], finish_reason: str | None) -> None:
        self.last_request["finish_reason"] = finish_reason
        missing = []
        for key in ("prompt_tokens", "completion_tokens"):
            val = usage.get(key)
            if type(val) is int and val >= 0:
                self.last_request[key] = val
                self.usage[key] += val
            else:
                missing.append(key)
        self.last_request["missing_usage_fields"] = missing
        if not missing:
            self.usage["requests_with_incomplete_usage"] -= 1
        p_details = usage.get("prompt_tokens_details")
        c_details = usage.get("completion_tokens_details")
        if isinstance(p_details, dict) and type(p_details.get("cached_tokens")) is int:
            self.last_request["cached_input_tokens"] = p_details["cached_tokens"]
        if isinstance(c_details, dict) and type(c_details.get("reasoning_tokens")) is int:
            self.last_request["reasoning_tokens"] = c_details["reasoning_tokens"]

    async def complete_json_async(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 320,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        """Run a lightweight non-streaming structured JSON completion (e.g. for rolling memory summarization)."""
        is_glm = "bigmodel.cn" in self.base_url.lower() or self.model.lower().startswith("glm")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort is not None and is_glm:
            payload["reasoning_effort"] = self.reasoning_effort

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self.usage["requests"] += 1
        self.usage["requests_with_incomplete_usage"] += 1
        client = self._get_client()
        req_timeout = min(self.timeout, timeout)
        response = await client.post(self.base_url, headers=headers, json=payload, timeout=req_timeout)
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        c0 = (body.get("choices") or [{}])[0]
        self._record_usage(usage, c0.get("finish_reason"))
        raw = str((c0.get("message") or {}).get("content") or "").strip()
        if not raw:
            return {}
        fence = _JSON_FENCE_RE.search(raw)
        candidate = fence.group(1) if fence else raw
        first_brace = candidate.find("{")
        last_brace = candidate.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidate = candidate[first_brace : last_brace + 1]
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else {}


class AsyncGLMDecisionModel(OpenAICompatibleDecisionModel):
    """Backward-compatible Zhipu GLM client preserving existing constructor defaults and public_configuration."""

