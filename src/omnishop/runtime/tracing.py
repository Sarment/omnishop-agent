"""Lightweight nested span tracing and OpenTelemetry-compatible JSON export."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import time
from typing import Any
from uuid import uuid4


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_ns: int
    end_ns: int | None = None
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"

    def finish(self, *, status: str = "ok", attributes: dict[str, Any] | None = None) -> None:
        if self.end_ns is None:
            self.end_ns = time.perf_counter_ns()
            self.duration_ms = round((self.end_ns - self.start_ns) / 1_000_000.0, 3)
        self.status = status
        if attributes:
            self.attributes.update(attributes)


class TraceCollector:
    """Collect nested execution spans and stage latency breakdowns without external dependencies."""

    def __init__(self, *, trace_id: str | None = None, service_name: str = "omnishop-agent"):
        self.trace_id = trace_id or uuid4().hex
        self.service_name = service_name
        self.spans: list[Span] = []
        self._stack: list[Span] = []
        self._ttft_ms_values: list[float] = []
        self._parallel_batches = 0

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any] | None = None):
        parent_id = self._stack[-1].span_id if self._stack else None
        current = Span(
            trace_id=self.trace_id,
            span_id=uuid4().hex[:16],
            parent_span_id=parent_id,
            name=name,
            start_ns=time.perf_counter_ns(),
            attributes=dict(attributes or {}),
        )
        self.spans.append(current)
        self._stack.append(current)
        try:
            yield current
        except Exception as error:
            current.finish(status="error", attributes={"error_type": type(error).__name__})
            raise
        else:
            current.finish()
        finally:
            if self._stack and self._stack[-1] is current:
                self._stack.pop()

    def record_ttft(self, ttft_ms: float | None) -> None:
        if ttft_ms is not None and ttft_ms >= 0:
            self._ttft_ms_values.append(float(ttft_ms))

    def record_parallel_batch(self) -> None:
        self._parallel_batches += 1

    def summary_ms(self) -> dict[str, float | int | None]:
        now_ns = time.perf_counter_ns()
        by_stage: dict[str, float] = {}
        turn_total = 0.0
        has_turn = False
        for item in self.spans:
            dur_ms = item.duration_ms if item.end_ns is not None else round((now_ns - item.start_ns) / 1_000_000.0, 3)
            if item.name == "turn":
                turn_total += dur_ms
                has_turn = True
            else:
                by_stage[item.name] = by_stage.get(item.name, 0.0) + dur_ms
        if not has_turn:
            turn_total = sum(by_stage.values())
        return {
            "trace_id": self.trace_id,
            "route_ms": round(by_stage.get("route", 0.0), 3),
            "llm_ttft_ms": round(self._ttft_ms_values[0], 3) if self._ttft_ms_values else None,
            "llm_total_ms": round(by_stage.get("llm_call", 0.0), 3),
            "tool_exec_ms": round(by_stage.get("tool_exec", 0.0), 3),
            "checkpoint_ms": round(by_stage.get("checkpoint", 0.0), 3),
            "parallel_batches": self._parallel_batches,
            "span_count": len(self.spans),
            "turn_total_ms": round(turn_total, 3),
        }

    def to_otlp_dict(self) -> dict[str, Any]:
        """Export spans in an OpenTelemetry OTLP-compatible JSON structure."""
        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": self.service_name}},
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "omnishop.runtime.tracing", "version": "1.0.0"},
                            "spans": [
                                {
                                    "traceId": item.trace_id,
                                    "spanId": item.span_id,
                                    "parentSpanId": item.parent_span_id or "",
                                    "name": item.name,
                                    "startTimeUnixNano": item.start_ns,
                                    "endTimeUnixNano": item.end_ns or item.start_ns,
                                    "status": {"code": 1 if item.status == "ok" else 2},
                                    "attributes": [
                                        {"key": k, "value": _otlp_attr_value(v)}
                                        for k, v in item.attributes.items()
                                    ],
                                }
                                for item in self.spans
                            ],
                        }
                    ],
                }
            ]
        }


def _otlp_attr_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}
