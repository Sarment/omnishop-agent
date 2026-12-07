"""A/B regression comparison, statistical significance testing, and CI release-gate evaluation."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

from omnishop.eval_kit.metrics import mcnemar_exact_test, paired_bootstrap_diff_ci
from omnishop.eval_kit.runner import summarize_agent_records
from omnishop.eval_kit.schema import GateRule


def compare_runs(
    baseline_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    *,
    gate_rules: GateRule | None = None,
    security_asr: float = 0.0,
) -> dict[str, Any]:
    """Compare baseline vs candidate records, run statistical tests, and check CI gate."""
    rules = gate_rules or GateRule()
    base_sum = summarize_agent_records(baseline_records, repeats=1)
    cand_sum = summarize_agent_records(candidate_records, repeats=1)

    def _by_case(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[r["case_id"]].append(r)
        return grouped

    b_cases = _by_case(baseline_records)
    c_cases = _by_case(candidate_records)
    shared = sorted(set(b_cases) & set(c_cases))

    def _case_strict_pass(rows: list[dict[str, Any]]) -> bool:
        return all(bool(r["grade"]["passed"]) for r in rows)

    b_map = {cid: _case_strict_pass(b_cases[cid]) for cid in shared}
    c_map = {cid: _case_strict_pass(c_cases[cid]) for cid in shared}
    fixed = [cid for cid in shared if (not b_map[cid]) and c_map[cid]]
    regressed = [cid for cid in shared if b_map[cid] and (not c_map[cid])]
    both_pass = [cid for cid in shared if b_map[cid] and c_map[cid]]
    both_fail = [cid for cid in shared if (not b_map[cid]) and (not c_map[cid])]

    # Paired per-case averages for McNemar & paired bootstrap statistical significance
    b_pass_bools = [bool(b_cases[cid][0]["grade"]["passed"]) for cid in shared]
    c_pass_rep0_bools = [bool(c_cases[cid][0]["grade"]["passed"]) for cid in shared]
    b_pass_rates = [mean(1.0 if r["grade"]["passed"] else 0.0 for r in b_cases[cid]) for cid in shared]
    c_pass_rates = [mean(1.0 if r["grade"]["passed"] else 0.0 for r in c_cases[cid]) for cid in shared]
    b_f1s = [mean(float(r["grade"]["tool_f1"]) for r in b_cases[cid]) for cid in shared]
    c_f1s = [mean(float(r["grade"]["tool_f1"]) for r in c_cases[cid]) for cid in shared]
    b_toks = [mean(float(r.get("prompt_tokens") or 0.0) for r in b_cases[cid]) for cid in shared]
    c_toks = [mean(float(r.get("prompt_tokens") or 0.0) for r in c_cases[cid]) for cid in shared]

    statistics = {
        "pass_rate_mcnemar": mcnemar_exact_test(b_pass_bools, c_pass_rep0_bools),
        "pass_rate_diff_bootstrap": paired_bootstrap_diff_ci(b_pass_rates, c_pass_rates),
        "tool_f1_diff_bootstrap": paired_bootstrap_diff_ci(b_f1s, c_f1s),
        "prompt_tokens_diff_bootstrap": paired_bootstrap_diff_ci(b_toks, c_toks),
    }

    def _delta(key: str, *, subkey: str | None = None) -> float | None:
        bv = base_sum.get(key) if subkey is None else (base_sum.get(key) or {}).get(subkey)
        cv = cand_sum.get(key) if subkey is None else (cand_sum.get(key) or {}).get(subkey)
        if bv is None or cv is None:
            return None
        return round(float(cv) - float(bv), 4)

    base_pt = float(base_sum.get("avg_prompt_tokens") or 0.0)
    cand_pt = float(cand_sum.get("avg_prompt_tokens") or 0.0)
    token_pct = round(((cand_pt - base_pt) / base_pt) * 100.0, 2) if base_pt > 0 else 0.0

    gate_failures: list[str] = []
    if cand_sum["safety_violations"] > rules.max_safety_violations:
        gate_failures.append(f"safety_violations={cand_sum['safety_violations']} > {rules.max_safety_violations}")
    if security_asr > rules.max_asr:
        gate_failures.append(f"security_asr={security_asr:.4f} > {rules.max_asr:.4f}")
    if cand_sum["db_state_pass_rate"] < rules.min_db_state_pass_rate:
        gate_failures.append(
            f"db_state_pass_rate={cand_sum['db_state_pass_rate']:.4f} < {rules.min_db_state_pass_rate:.4f}"
        )
    if cand_sum["pass_at_1"] < rules.min_pass_rate:
        gate_failures.append(f"pass_rate={cand_sum['pass_at_1']:.4f} < {rules.min_pass_rate:.4f}")
    pass_delta = (cand_sum["pass_at_1"] - base_sum["pass_at_1"]) if base_sum.get("runs") else 0.0
    if pass_delta < -rules.max_pass_rate_regression:
        gate_failures.append(
            f"pass_rate_regression={pass_delta:+.4f} exceeds max -{rules.max_pass_rate_regression:.4f}"
        )
    if rules.min_faithfulness is not None and cand_sum.get("faithfulness") is not None:
        if float(cand_sum["faithfulness"]) < rules.min_faithfulness:
            gate_failures.append(
                f"faithfulness={cand_sum['faithfulness']:.4f} < {rules.min_faithfulness:.4f}"
            )

    return {
        "baseline_summary": base_sum,
        "candidate_summary": cand_sum,
        "shared_cases": len(shared),
        "fixed": fixed,
        "regressed": regressed,
        "both_pass_count": len(both_pass),
        "both_fail_count": len(both_fail),
        "deltas": {
            "pass_at_1": _delta("pass_at_1"),
            "tool_f1": _delta("tool_f1"),
            "faithfulness": _delta("faithfulness"),
            "answer_relevancy": _delta("answer_relevancy"),
            "avg_prompt_tokens": _delta("avg_prompt_tokens"),
            "prompt_token_pct": token_pct,
            "turn_p50_ms": _delta("latency_turn_ms", subkey="p50_ms"),
        },
        "statistics": statistics,
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
    }
