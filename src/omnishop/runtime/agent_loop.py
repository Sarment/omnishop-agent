"""Domain-independent bounded model-directed tool execution loop."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
import sqlite3
from time import monotonic, sleep as time_sleep
from typing import Any, Callable

from omnishop.runtime.checkpoint_execution import CheckpointAdmissionError, RunCancelled
from omnishop.runtime.execution import LimitExceeded, retry_delay_seconds, transient_error
from omnishop.runtime.step_store import StepConflict


STATUSES = {"ok", "conversation", "clarification_needed", "no_match", "forbidden", "unavailable"}


@dataclass
class Reply:
    status: str
    text: str | None = None
    citations: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


def tool_message(name, result):
    return {"role": "tool", "name": name, "content": json.dumps(result, ensure_ascii=False)}


def default_project_context(turn_messages):
    refs = set()
    for message in turn_messages:
        if message.get("role") == "tool":
            payload = json.loads(message["content"])
            if isinstance(payload, dict):
                refs.update(ref for ref in payload.get("evidence_refs", []) if isinstance(ref, str))
    return list(turn_messages), refs


def default_summarize_tool_result(_name, result):
    if isinstance(result, dict) and result.get("status") in {"ok", "write_outcome_unknown"}:
        return result
    return None


def default_validate_reply(decision, allowed_refs, trace):
    status, content, citations = decision.get("status"), decision.get("text"), decision.get("citations")
    if (decision.keys() != {"action", "status", "text", "citations"} or decision["action"] != "reply"
            or not isinstance(status, str) or status not in STATUSES or not isinstance(content, str)
            or not content.strip() or len(content) > 4000 or not isinstance(citations, list)
            or not all(isinstance(ref, str) and ref in allowed_refs for ref in citations)
            or status == "ok" and not citations):
        return "invalid_reply_contract"
    if status == "no_match" and not any(event["status"] == "no_match" for event in trace):
        return "no_match_without_tool_result"
    return None


def default_build_reply_request(policy, messages, turn_start, *, error_feedback=None):
    suffix = ("\nThe host has closed tool execution for this turn. Return a JSON reply object with keys "
              "status, text, and citations using only already-observed evidence.")
    if error_feedback:
        suffix += f"\nThe previous reply failed validation ({error_feedback}). Fix it and return a valid reply."
    return policy + suffix, [*messages[:turn_start], *(m for m in messages[turn_start:] if m["role"] != "assistant")]


@dataclass(frozen=True)
class LoopHooks:
    prepare_tool_call: Callable[[str, dict, dict], tuple[dict, dict | None]] | None = None
    after_tool_call: Callable[[str, dict, dict, dict, dict], dict | None] | None = None
    project_context: Callable[[list[dict]], tuple[list[dict], set[str]]] = default_project_context
    summarize_tool_result: Callable[[str, dict], dict | None] = default_summarize_tool_result
    validate_reply: Callable[[dict, set[str], list[dict]], str | None] = default_validate_reply
    build_reply_request: Callable[..., tuple[str, list[dict]]] = default_build_reply_request
    context_projection_version: str | None = None
    reply_context_version: str | None = None


class AgentLoop:
    """Generic bounded agent loop managing model retries, self-correction, tools, and checkpoints."""

    def __init__(self, model, tool_registry, tool_runner, limits, *, hooks=None,
                 sleep=time_sleep, retry_base_seconds=0.2, retry_cap_seconds=8.0):
        self.model = model
        self.tool_registry = tool_registry
        self.tool_runner = tool_runner
        self.limits = limits
        self.hooks = hooks or LoopHooks()
        self.sleep = sleep
        self.retry_base_seconds = retry_base_seconds
        self.retry_cap_seconds = retry_cap_seconds

    def call_model(self, policy, messages, *, turn_start, budget, model_calls, execution_events,
                   checkpoints=None, reply_only=False, error_feedback=None):
        if reply_only:
            policy, messages = self.hooks.build_reply_request(
                policy, messages, turn_start, error_feedback=error_feedback,
            )
        attempts = 1 if error_feedback else self.limits.max_model_attempts
        for attempt in range(attempts):
            event: dict[str, Any] = {
                "kind": "model",
                "attempt": attempt + 1,
                "turn_start": turn_start,
                "request_sha256": sha256(json.dumps([policy, messages], ensure_ascii=False).encode()).hexdigest(),
            }
            if self.hooks.context_projection_version is not None:
                event["context_projection"] = self.hooks.context_projection_version
            if reply_only:
                event["reply_only"] = True
                if self.hooks.reply_context_version is not None:
                    event["reply_context_version"] = self.hooks.reply_context_version
            if error_feedback:
                event["reply_correction_reason"] = error_feedback
                if error_feedback == "no_match_without_tool_result":
                    event["correct_no_match"] = True
            ordinal = None
            if checkpoints is None:
                budget.before_model(policy, messages)
            else:
                budget.check_model(policy, messages)
                ordinal = checkpoints.admit_model_attempt(event["request_sha256"])
                budget.model_calls += 1
                budget.check()
            provider = getattr(self.model, "delegate", self.model)
            usage_before = dict(getattr(provider, "usage", {}))
            decision = None
            retry_error = None
            try:
                bounded = getattr(self.model, "decide_bounded", None)
                if not getattr(self.model, "supports_bounded_calls", bounded is not None):
                    bounded = None
                event["bounded_adapter"] = bounded is not None
                remaining = budget.remaining()
                event["request_limits"] = {
                    "timeout_seconds": remaining,
                    "max_output_tokens": self.limits.max_output_tokens,
                }
                decision = (
                    bounded(policy, messages, timeout=remaining, max_output_tokens=self.limits.max_output_tokens)
                    if bounded else self.model.decide(policy, messages)
                )
                if reply_only and isinstance(decision, dict) and decision.keys() == {"status", "text", "citations"}:
                    event["raw_decision"] = decision
                    decision = {"action": "reply", **decision}
                if (isinstance(decision, dict) and decision.get("action") == "tool"
                        and decision.keys() == {"action", "name", "arguments", "citations"}
                        and decision["citations"] == []):
                    spec = self.tool_registry.get(decision["name"])
                    if spec is not None and spec.effect == "read":
                        event["raw_decision"] = decision
                        decision = {key: value for key, value in decision.items() if key != "citations"}
                event.update(status="ok", decision=decision)
            except (OSError, ValueError) as error:
                event.update(status="error", error_type=type(error).__name__)
                event["retryable"] = transient_error(error)
                if not event["retryable"] or attempt + 1 >= attempts:
                    raise
                retry_error = error
            finally:
                metadata = getattr(provider, "last_request", {})
                if usage_before and usage_before == getattr(provider, "usage", {}):
                    metadata = {}
                allowed = {
                    "seconds", "prompt_tokens", "completion_tokens",
                    "cached_input_tokens", "reasoning_tokens", "finish_reason", "missing_usage_fields",
                }
                metadata = {key: value for key, value in metadata.items() if key in allowed}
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
            delay = retry_delay_seconds(
                attempt,
                base=self.retry_base_seconds,
                cap=self.retry_cap_seconds,
                error=retry_error,
                remaining=budget.remaining(),
            )
            if delay > 0:
                self.sleep(delay)

    def run_steps(self, frame, *, budget, tools, access_provider, model_calls, execution_events,
                  checkpoints=None, resumable_turns=False, pending_write_count=0,
                  approved_write_guard=None, build_checkpoint_frame=None,
                  on_complete=None, on_failed=None):
        policy, messages, turn = frame["policy"], frame["messages"], frame["turn"]
        available_refs, refs = set(frame["available_refs"]), set(frame["refs"])
        trace, memory = frame["trace"], frame["memory"]

        def fail(status, reason=None):
            if on_failed is not None:
                return on_failed(status, reason)
            return Reply(status, trace=trace, diagnostics={"reason": reason} if reason else {})

        for step in range(frame["step"], self.limits.max_tool_calls + 1):
            try:
                if (resumable_turns and not pending_write_count and checkpoints is not None
                        and not checkpoints.storage_error and build_checkpoint_frame is not None):
                    checkpoints.save_continuation(build_checkpoint_frame(step))
                visible_turn, visible_refs = self.hooks.project_context(turn)
                allowed_refs = visible_refs | available_refs
                decision = self.call_model(
                    policy, messages + visible_turn, turn_start=len(messages), budget=budget,
                    model_calls=model_calls, execution_events=execution_events,
                    checkpoints=checkpoints, reply_only=(step == self.limits.max_tool_calls),
                )
                if isinstance(decision, dict) and decision.get("action") == "reply":
                    reply_error = self.hooks.validate_reply(decision, allowed_refs, trace)
                    if reply_error and any(item["status"] == "ok" for item in trace):
                        decision = self.call_model(
                            policy, messages + visible_turn, turn_start=len(messages), budget=budget,
                            model_calls=model_calls, execution_events=execution_events,
                            checkpoints=checkpoints, reply_only=True, error_feedback=reply_error,
                        )
                        if not isinstance(decision, dict) or decision.get("action") != "reply":
                            return fail("invalid_model_decision", "reply_correction_returned_non_reply")
            except RunCancelled:
                return fail("cancelled", "host_cancelled_tool_run")
            except CheckpointAdmissionError:
                return fail("runtime_unavailable", "checkpoint_model_admission_unavailable")
            except (sqlite3.Error, StepConflict):
                return fail("runtime_unavailable", "checkpoint_continuation_unavailable")
            except LimitExceeded as error:
                return fail("budget_exhausted", error.reason)
            except (OSError, ValueError):
                return fail("model_error")

            if not isinstance(decision, dict):
                return fail("invalid_model_decision")
            action = decision.get("action")
            if action == "reply":
                if error := self.hooks.validate_reply(decision, allowed_refs, trace):
                    return fail("invalid_model_decision", error)
                if on_complete is not None:
                    on_complete(decision, visible_turn)
                return Reply(decision["status"], decision["text"], decision["citations"], trace)
            if action != "tool" or decision.keys() != {"action", "name", "arguments"}:
                return fail("invalid_model_decision")
            if step == self.limits.max_tool_calls:
                return fail("tool_limit")

            name, requested = decision.get("name"), decision.get("arguments")
            start = monotonic()
            event: dict[str, Any] = {"tool": name if isinstance(name, str) else None}
            spec = self.tool_registry.get(name)
            if spec is not None:
                event["tool_version"] = spec.version
            args = requested
            if spec is None:
                result = {"status": "invalid_arguments"}
            elif name not in tools:
                result = {"status": "forbidden"}
            elif spec.validator(requested) is not True:
                result = spec.invalid_arguments(requested)
            elif approved_write_guard is not None and (guard_error := approved_write_guard(name, requested, spec)):
                result = guard_error
            else:
                short_circuit = None
                if self.hooks.prepare_tool_call is not None:
                    args, short_circuit = self.hooks.prepare_tool_call(name, requested, event)
                if short_circuit is not None:
                    result = short_circuit
                else:
                    try:
                        result = self.tool_runner.run(
                            name, args, limits=self.limits, budget=budget,
                            access_provider=access_provider, on_attempt=execution_events.append,
                        )
                    except LimitExceeded as error:
                        return fail("budget_exhausted", error.reason)
            if result.get("status") == "cancelled":
                return fail("cancelled", "host_cancelled_tool_run")
            confirmation = (self.hooks.after_tool_call(name, requested, args, result, event)
                            if self.hooks.after_tool_call is not None else None)
            evidence = result.get("evidence_refs", [])
            event.update(status=result["status"], evidence_refs=evidence, latency_ms=round((monotonic() - start) * 1000, 2))
            trace.append(event)
            execution_events.append({"kind": "tool", "decision": decision, "trace": dict(event), "result": result})
            refs.update(evidence)
            if summary := self.hooks.summarize_tool_result(name, result):
                memory.append((name, summary))
            turn.extend((
                {"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)},
                tool_message(name, result),
            ))
            if confirmation is not None and resumable_turns:
                    if checkpoints is None or checkpoints.storage_error or pending_write_count or build_checkpoint_frame is None:
                        return fail("runtime_unavailable", "confirmation_wait_not_saved")
                    try:
                        if not checkpoints.save_continuation(build_checkpoint_frame(step + 1), confirmation=confirmation):
                            return fail("runtime_unavailable", "confirmation_wait_not_saved")
                    except RunCancelled:
                        return fail("cancelled", "host_cancelled_tool_run")
                    except LimitExceeded as error:
                        return fail("budget_exhausted", error.reason)
                    except (OSError, sqlite3.Error, ValueError):
                        return fail("runtime_unavailable", "confirmation_wait_not_saved")
                    return Reply("waiting_confirmation", citations=evidence, trace=trace,
                                 diagnostics={"confirmation": confirmation})
        return fail("tool_limit")
