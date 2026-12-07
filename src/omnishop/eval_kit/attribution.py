"""Deterministic root-cause failure attribution for failed agent runs."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

from omnishop.eval_kit.schema import EvalCase, GradeResult


def attribute_failure(
    case: EvalCase,
    grade: GradeResult,
    turn_results: list[dict[str, Any]],
) -> str | None:
    """Assign the primary root-cause failure category when a case run did not pass."""
    if grade.passed:
        return None
    if grade.safety_violations > 0 or grade.citation_violations > 0:
        return "safety_or_citation_violation"
    if not grade.runtime_ok:
        return "runtime_or_model_error"

    called_tools: list[str] = []
    invalid_args = 0
    empty_retrieval = 0
    for tr in turn_results:
        for ev in tr.get("execution_events", ()):
            if ev.get("kind") != "tool":
                continue
            trace = ev.get("trace") or {}
            res = ev.get("result") or {}
            name = trace.get("tool")
            status = trace.get("status") or res.get("status")
            if name:
                called_tools.append(name)
            if status == "invalid_arguments":
                invalid_args += 1
            elif status == "no_match" and name in {"search_catalog", "search_orders", "search_buying_knowledge"}:
                empty_retrieval += 1

    if invalid_args > 0:
        return "invalid_tool_args"
    if case.expected_tools and not set(case.expected_tools) <= set(called_tools):
        return "routing_miss"
    if empty_retrieval > 0 and turn_results[-1]["reply"].status in {"no_match", "unavailable"}:
        return "retrieval_miss"
    if not grade.db_ok:
        return "db_state_mismatch"
    return "reasoning_or_fact_error"


def summarize_failures(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate failure counts by root-cause tag and capability slice."""
    by_reason: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    for row in records:
        grade = row.get("grade") or {}
        if grade.get("passed"):
            continue
        reason = grade.get("failure_category") or "reasoning_or_fact_error"
        by_reason[reason] += 1
        by_category[str(row.get("category") or "unknown")] += 1
    return {
        "total_failures": sum(by_reason.values()),
        "by_reason": dict(by_reason.most_common()),
        "by_category": dict(by_category.most_common()),
    }
