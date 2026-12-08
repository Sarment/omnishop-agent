"""Async domain-independent agent loop supporting parallel read-tool calls, tracing, and SSE events."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from hashlib import sha256
import inspect
import json
import sqlite3
from time import monotonic
from typing import Any, Awaitable, Callable

from omnishop.runtime.agent_loop import (
    LoopHooks,
    Reply,
    STATUSES,
    default_validate_reply,
    tool_message,
)
from omnishop.runtime.checkpoint_execution import CheckpointAdmissionError, RunCancelled
from omnishop.runtime.execution import LimitExceeded, retry_delay_seconds, transient_error
from omnishop.runtime.step_store import StepConflict
from omnishop.runtime.tracing import TraceCollector


def _is_transient_error(error: Exception) -> bool:
    if transient_error(error):
        return True
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int) and status in {429, 500, 502, 503, 504}:
        return True
    name = type(error).__name__
    return name in {"ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "RemoteProtocolError", "ConnectError"}


def _async_retry_delay(attempt: int, *, base: float, cap: float, error: Exception, remaining: float) -> float:
    response = getattr(error, "response", None)
    if response is not None and getattr(response, "headers", None):
        raw = response.headers.get("Retry-After")
        if isinstance(raw, str) and raw.strip():
            try:
                val = float(raw.strip())
                if val > 0:
                    return min(cap, val, max(0.0, remaining * 0.5))
            except ValueError:
                pass
    return retry_delay_seconds(attempt, base=base, cap=cap, error=error, remaining=remaining)


class AsyncAgentLoop:
    """Async bounded loop with read-tool concurrency, dynamic tool fallback, tracing, and SSE callbacks."""

    def __init__(
        self,
        model,
        tool_registry,
        tool_runner,
        limits,
        *,
        hooks: LoopHooks | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        retry_base_seconds: float = 0.2,
        retry_cap_seconds: float = 8.0,
        parallel_read_tools: bool = True,
        enable_self_correction: bool = True,
        max_reply_repairs: int = 2,
    ):
        self.model = model
        self.tool_registry = tool_registry
        self.tool_runner = tool_runner
        self.limits = limits
        self.hooks = hooks or LoopHooks()
        self.sleep = sleep
        self.retry_base_seconds = retry_base_seconds
        self.retry_cap_seconds = retry_cap_seconds
        self.parallel_read_tools = parallel_read_tools
        self.enable_self_correction = enable_self_correction
        self.max_reply_repairs = max(1, int(max_reply_repairs))

    @staticmethod
    async def _emit(on_event: Callable[[dict[str, Any]], Any] | None, event_type: str, payload: dict[str, Any]) -> None:
        if on_event is None:
            return
        maybe = on_event({"type": event_type, "data": payload})
        if inspect.isawaitable(maybe):
            await maybe

    async def call_model(
        self,
        policy: str,
        messages: list[dict],
        *,
        turn_start: int,
        budget,
        active_tools: dict[str, dict],
        model_calls: list[dict],
        execution_events: list[dict],
        tracer: TraceCollector | None = None,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
        checkpoints=None,
        reply_only: bool = False,
        error_feedback: str | None = None,
        policy_builder: Callable[[dict[str, dict]], str] | None = None,
    ) -> dict[str, Any]:
        call_policy = policy_builder(active_tools) if (policy_builder and not reply_only) else policy
        if reply_only:
            call_policy, messages = self.hooks.build_reply_request(
                call_policy, messages, turn_start, error_feedback=error_feedback,
            )
        attempts = 1 if error_feedback else self.limits.max_model_attempts
        for attempt in range(attempts):
            event: dict[str, Any] = {
                "kind": "model",
                "attempt": attempt + 1,
                "turn_start": turn_start,
                "request_sha256": sha256(json.dumps([call_policy, messages], ensure_ascii=False).encode()).hexdigest(),
            }
            if reply_only:
                event["reply_only"] = True
            if error_feedback:
                event["reply_correction_reason"] = error_feedback
            ordinal = None
            if checkpoints is None:
                budget.before_model(call_policy, messages)
            else:
                budget.check_model(call_policy, messages)
                ordinal = checkpoints.admit_model_attempt(event["request_sha256"])
                budget.model_calls += 1
                budget.check()

            provider = getattr(self.model, "delegate", self.model)
            usage_before = dict(getattr(provider, "usage", {}))
            decision = None
            retry_error = None

            async def _on_delta(chunk: str) -> None:
                if chunk:
                    await self._emit(on_event, "token", {"text": chunk})

            span_ctx = tracer.span("llm_call", {"attempt": attempt + 1, "reply_only": reply_only}) if tracer else None
            try:
                if span_ctx:
                    span_ctx.__enter__()
                remaining = budget.remaining()
                async_decide = getattr(self.model, "decide_async", None)
                if callable(async_decide):
                    decision = await async_decide(
                        call_policy,
                        messages,
                        tools=None if reply_only else active_tools,
                        timeout=remaining,
                        max_output_tokens=self.limits.max_output_tokens,
                        on_delta=_on_delta if on_event is not None else None,
                    )
                else:
                    bounded = getattr(self.model, "decide_bounded", None)
                    if bounded:
                        decision = await asyncio.to_thread(
                            bounded, call_policy, messages,
                            timeout=remaining, max_output_tokens=self.limits.max_output_tokens,
                        )
                    else:
                        decision = await asyncio.to_thread(self.model.decide, call_policy, messages)
                if reply_only and isinstance(decision, dict) and decision.keys() == {"status", "text", "citations"}:
                    decision = {"action": "reply", **decision}
                event.update(status="ok", decision=decision)
                if span_ctx:
                    span_ctx.__exit__(None, None, None)
            except Exception as error:
                if span_ctx:
                    span_ctx.__exit__(type(error), error, error.__traceback__)
                event.update(status="error", error_type=type(error).__name__)
                event["retryable"] = _is_transient_error(error)
                if not event["retryable"] or attempt + 1 >= attempts:
                    raise
                retry_error = error
            finally:
                metadata = dict(getattr(provider, "last_request", {}))
                if usage_before and usage_before == getattr(provider, "usage", {}):
                    metadata = {}
                allowed = {
                    "seconds", "ttft_ms", "prompt_tokens", "completion_tokens",
                    "cached_input_tokens", "reasoning_tokens", "finish_reason", "missing_usage_fields",
                }
                metadata = {key: value for key, value in metadata.items() if key in allowed}
                if tracer is not None and "ttft_ms" in metadata:
                    tracer.record_ttft(metadata["ttft_ms"])
                model_calls.append(metadata)
                budget.observe_usage(metadata)
                event["model_call"] = metadata
                execution_events.append(event)
                if ordinal is not None and "status" in event:
                    checkpoints.finish_model_attempt(ordinal, status=event["status"], metadata=metadata)
            if checkpoints is not None:
                checkpoints.check_model_admission()
            terminal_reply = event["status"] == "ok" and isinstance(decision, dict) and decision.get("action") == "reply"
            budget.check(check_reported_tokens=not terminal_reply)
            if event["status"] == "ok":
                return decision
            delay = _async_retry_delay(
                attempt,
                base=self.retry_base_seconds,
                cap=self.retry_cap_seconds,
                error=retry_error,
                remaining=budget.remaining(),
            )
            if delay > 0:
                await self.sleep(delay)
        raise RuntimeError("unreachable")

    def _run_single_tool_sync(self, name, args, *, budget, access_provider, execution_events):
        return self.tool_runner.run(
            name,
            args,
            limits=self.limits,
            budget=budget,
            access_provider=access_provider,
            on_attempt=execution_events.append,
        )

    async def run_steps(
        self,
        frame: dict[str, Any],
        *,
        budget,
        tools: dict[str, dict],
        access_provider: Callable[[], dict],
        model_calls: list[dict],
        execution_events: list[dict],
        fallback_tools: dict[str, dict] | None = None,
        policy_builder: Callable[[dict[str, dict]], str] | None = None,
        tracer: TraceCollector | None = None,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
        checkpoints=None,
        resumable_turns: bool = False,
        pending_write_count: int = 0,
        approved_write_guard=None,
        build_checkpoint_frame=None,
        on_complete=None,
        on_failed=None,
    ) -> Reply:
        tracer = tracer or TraceCollector()
        policy, messages, turn = frame["policy"], frame["messages"], list(frame["turn"])
        available_refs, refs = set(frame["available_refs"]), set(frame["refs"])
        trace, memory = list(frame["trace"]), list(frame["memory"])
        active_tools = dict(tools)
        routing_fallback_triggered = False
        parallel_batches = 0

        def fail(status: str, reason: str | None = None) -> Reply:
            diag = {"reason": reason} if reason else {}
            diag["trace_summary"] = tracer.summary_ms()
            diag["routing_fallback_triggered"] = routing_fallback_triggered
            diag["parallel_batches"] = parallel_batches
            if on_failed is not None:
                reply = on_failed(status, reason)
                reply.diagnostics.setdefault("trace_summary", diag["trace_summary"])
                reply.diagnostics["routing_fallback_triggered"] = routing_fallback_triggered
                reply.diagnostics["parallel_batches"] = parallel_batches
                return reply
            return Reply(status, trace=trace, diagnostics=diag)

        with tracer.span("turn"):
            for step in range(frame["step"], self.limits.max_tool_calls + 1):
                try:
                    if (
                        resumable_turns
                        and not pending_write_count
                        and checkpoints is not None
                        and not checkpoints.storage_error
                        and build_checkpoint_frame is not None
                    ):
                        with tracer.span("checkpoint"):
                            checkpoints.save_continuation(build_checkpoint_frame(step))
                    visible_turn, visible_refs = self.hooks.project_context(turn)
                    allowed_refs = visible_refs | available_refs
                    reply_only = step == self.limits.max_tool_calls
                    decision = await self.call_model(
                        policy,
                        messages + visible_turn,
                        turn_start=len(messages),
                        budget=budget,
                        active_tools=active_tools,
                        model_calls=model_calls,
                        execution_events=execution_events,
                        tracer=tracer,
                        on_event=on_event,
                        checkpoints=checkpoints,
                        reply_only=reply_only,
                        policy_builder=policy_builder,
                    )
                    if isinstance(decision, dict) and decision.get("action") == "reply":
                        reply_error = self.hooks.validate_reply(decision, allowed_refs, trace)
                        for _repair in range(self.max_reply_repairs):
                            if not reply_error or not self.enable_self_correction:
                                break
                            decision = await self.call_model(
                                policy,
                                messages + visible_turn,
                                turn_start=len(messages),
                                budget=budget,
                                active_tools=active_tools,
                                model_calls=model_calls,
                                execution_events=execution_events,
                                tracer=tracer,
                                on_event=on_event,
                                checkpoints=checkpoints,
                                reply_only=True,
                                error_feedback=reply_error,
                                policy_builder=policy_builder,
                            )
                            if not isinstance(decision, dict) or decision.get("action") != "reply":
                                await self._emit(on_event, "error", {"status": "invalid_model_decision"})
                                return fail("invalid_model_decision", "reply_correction_returned_non_reply")
                            reply_error = self.hooks.validate_reply(decision, allowed_refs, trace)
                except RunCancelled:
                    return fail("cancelled", "host_cancelled_tool_run")
                except CheckpointAdmissionError:
                    return fail("runtime_unavailable", "checkpoint_model_admission_unavailable")
                except (sqlite3.Error, StepConflict):
                    return fail("runtime_unavailable", "checkpoint_continuation_unavailable")
                except LimitExceeded as error:
                    return fail("budget_exhausted", error.reason)
                except Exception as error:
                    if isinstance(error, (OSError, ValueError)) or type(error).__module__.startswith("httpx"):
                        return fail("model_error", type(error).__name__)
                    raise

                if not isinstance(decision, dict):
                    return fail("invalid_model_decision")
                action = decision.get("action")
                if action == "reply":
                    if error := self.hooks.validate_reply(decision, allowed_refs, trace):
                        return fail("invalid_model_decision", error)
                    if on_complete is not None:
                        on_complete(decision, visible_turn)
                    summary = tracer.summary_ms()
                    await self._emit(
                        on_event,
                        "reply",
                        {"status": decision["status"], "text": decision["text"], "citations": decision["citations"]},
                    )
                    await self._emit(on_event, "trace", summary)
                    return Reply(
                        decision["status"],
                        decision["text"],
                        decision["citations"],
                        trace,
                        diagnostics={
                            "trace_summary": summary,
                            "otlp": tracer.to_otlp_dict(),
                            "routing_fallback_triggered": routing_fallback_triggered,
                            "parallel_batches": parallel_batches,
                        },
                    )

                if action == "tool":
                    batch = [{"id": decision.get("id"), "name": decision.get("name"), "arguments": decision.get("arguments")}]
                elif action == "tools" and isinstance(decision.get("calls"), list) and decision["calls"]:
                    batch = decision["calls"]
                else:
                    return fail("invalid_model_decision")

                if step == self.limits.max_tool_calls:
                    return fail("tool_limit")

                # Dynamic fallback widening if the model asks for an authorized tool pruned by the router.
                if fallback_tools is not None and not routing_fallback_triggered:
                    needed = [c.get("name") for c in batch if isinstance(c, dict)]
                    if any(isinstance(n, str) and n not in active_tools and n in fallback_tools for n in needed):
                        active_tools = dict(fallback_tools)
                        routing_fallback_triggered = True
                        await self._emit(on_event, "route_fallback", {"expanded_tools": len(active_tools)})

                # Validate and prepare each call before scheduling.
                prepared: list[dict[str, Any]] = []
                all_read_executable = len(batch) > 1 and self.parallel_read_tools
                for idx, call in enumerate(batch):
                    name = call.get("name") if isinstance(call, dict) else None
                    requested = call.get("arguments") if isinstance(call, dict) else None
                    call_id = call.get("id") if isinstance(call, dict) else None
                    spec = self.tool_registry.get(name)
                    event: dict[str, Any] = {"tool": name if isinstance(name, str) else None}
                    if spec is not None:
                        event["tool_version"] = spec.version
                        if spec.effect != "read":
                            all_read_executable = False
                    else:
                        all_read_executable = False

                    pre_result = None
                    args = requested
                    if spec is None:
                        pre_result = {"status": "invalid_arguments"}
                        all_read_executable = False
                    elif name not in active_tools:
                        pre_result = {"status": "forbidden"}
                        all_read_executable = False
                    elif spec.validator(requested) is not True:
                        pre_result = spec.invalid_arguments(requested)
                        all_read_executable = False
                    elif approved_write_guard is not None and (guard_error := approved_write_guard(name, requested, spec)):
                        pre_result = guard_error
                        all_read_executable = False
                    elif self.hooks.prepare_tool_call is not None:
                        args, short_circuit = self.hooks.prepare_tool_call(name, requested, event)
                        if short_circuit is not None:
                            pre_result = short_circuit
                            all_read_executable = False

                    prepared.append({
                        "idx": idx,
                        "id": call_id or f"call_{step}_{idx}",
                        "name": name,
                        "requested": requested,
                        "args": args,
                        "spec": spec,
                        "event": event,
                        "pre_result": pre_result,
                    })

                assistant_msg: dict[str, Any] = {"role": "assistant"}
                if any(call.get("id") for call in batch if isinstance(call, dict)):
                    assistant_msg["content"] = decision.get("assistant_content") or ""
                    assistant_msg["tool_calls"] = [
                        {
                            "id": item["id"],
                            "type": "function",
                            "function": {
                                "name": item["name"],
                                "arguments": json.dumps(item["requested"], ensure_ascii=False),
                            },
                        }
                        for item in prepared
                    ]
                else:
                    assistant_msg["content"] = json.dumps(decision, ensure_ascii=False)
                turn.append(assistant_msg)

                for item in prepared:
                    await self._emit(on_event, "tool_start", {"tool": item["name"], "arguments": item["requested"], "parallel": all_read_executable})

                if all_read_executable:
                    parallel_batches += 1
                    tracer.record_parallel_batch()

                    async def _exec_one(item_obj: dict[str, Any]) -> tuple[dict[str, Any], float]:
                        t0 = monotonic()
                        with tracer.span("tool_exec", {"tool": item_obj["name"], "parallel": True}):
                            res = await asyncio.to_thread(
                                self._run_single_tool_sync,
                                item_obj["name"],
                                item_obj["args"],
                                budget=budget,
                                access_provider=access_provider,
                                execution_events=execution_events,
                            )
                        return res, (monotonic() - t0) * 1000.0

                    try:
                        outcomes = await asyncio.gather(*(_exec_one(item) for item in prepared))
                    except LimitExceeded as error:
                        return fail("budget_exhausted", error.reason)
                else:
                    outcomes = []
                    for item in prepared:
                        t0 = monotonic()
                        if item["pre_result"] is not None:
                            outcomes.append((item["pre_result"], (monotonic() - t0) * 1000.0))
                            continue
                        with tracer.span("tool_exec", {"tool": item["name"], "parallel": False}):
                            try:
                                res = await asyncio.to_thread(
                                    self._run_single_tool_sync,
                                    item["name"],
                                    item["args"],
                                    budget=budget,
                                    access_provider=access_provider,
                                    execution_events=execution_events,
                                )
                            except LimitExceeded as error:
                                return fail("budget_exhausted", error.reason)
                        outcomes.append((res, (monotonic() - t0) * 1000.0))

                confirmation_halt = None
                for item, (result, latency_ms) in zip(prepared, outcomes, strict=True):
                    name = item["name"]
                    if result.get("status") == "cancelled":
                        return fail("cancelled", "host_cancelled_tool_run")
                    confirmation = (
                        self.hooks.after_tool_call(name, item["requested"], item["args"], result, item["event"])
                        if self.hooks.after_tool_call is not None
                        else None
                    )
                    evidence = result.get("evidence_refs", [])
                    item["event"].update(
                        status=result["status"],
                        evidence_refs=evidence,
                        latency_ms=round(latency_ms, 2),
                        parallel=all_read_executable,
                    )
                    trace.append(item["event"])
                    execution_events.append({
                        "kind": "tool",
                        "decision": {"action": "tool", "name": name, "arguments": item["requested"]},
                        "trace": dict(item["event"]),
                        "result": result,
                    })
                    refs.update(evidence)
                    if summary_item := self.hooks.summarize_tool_result(name, result):
                        memory.append((name, summary_item))

                    msg = tool_message(name, result)
                    if assistant_msg.get("tool_calls"):
                        msg["tool_call_id"] = item["id"]
                    turn.append(msg)

                    await self._emit(
                        on_event,
                        "tool_end",
                        {"tool": name, "status": result["status"], "latency_ms": round(latency_ms, 2), "parallel": all_read_executable},
                    )
                    if confirmation is not None and resumable_turns:
                        confirmation_halt = (confirmation, evidence)
                        break

                if confirmation_halt is not None:
                    confirmation, evidence = confirmation_halt
                    if checkpoints is None or checkpoints.storage_error or pending_write_count or build_checkpoint_frame is None:
                        return fail("runtime_unavailable", "confirmation_wait_not_saved")
                    try:
                        with tracer.span("checkpoint"):
                            if not checkpoints.save_continuation(build_checkpoint_frame(step + 1), confirmation=confirmation):
                                return fail("runtime_unavailable", "confirmation_wait_not_saved")
                    except RunCancelled:
                        return fail("cancelled", "host_cancelled_tool_run")
                    except LimitExceeded as error:
                        return fail("budget_exhausted", error.reason)
                    except (OSError, sqlite3.Error, ValueError):
                        return fail("runtime_unavailable", "confirmation_wait_not_saved")
                    summary = tracer.summary_ms()
                    await self._emit(on_event, "trace", summary)
                    return Reply(
                        "waiting_confirmation",
                        citations=evidence,
                        trace=trace,
                        diagnostics={"confirmation": confirmation, "trace_summary": summary},
                    )
        return fail("tool_limit")
