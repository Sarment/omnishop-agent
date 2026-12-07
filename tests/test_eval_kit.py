import asyncio
import json

import pytest

from omnishop.eval_kit.attribution import attribute_failure, summarize_failures
from omnishop.eval_kit.compare import compare_runs
from omnishop.eval_kit.datasets import load_esci_jsonl
from omnishop.eval_kit.metrics import (
    attack_success_rate,
    cohens_kappa,
    context_precision_at_k,
    context_recall_at_k,
    cost_per_successful_task,
    hit_rate_at_k,
    latency_percentiles,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    pass_at_k,
    pass_pow_k,
    precision_at_k,
    recall_at_k,
    redundant_call_rate,
    tool_argument_accuracy,
    tool_selection_prf,
)
from omnishop.eval_kit.report import render_html_report, render_markdown_report
from omnishop.eval_kit.runner import EvalRunner
from omnishop.eval_kit.schema import CaseRunRecord, EvalCase, EvalStep, GateRule, GradeResult
from omnishop.runtime.agent_loop import Reply


def test_rag_and_agent_metrics_math():
    ranking = ["d1", "d2", "d3", "d4", "d5"]
    rel = {"d2": 3, "d4": 1, "d6": 2}  # ESCI-style graded relevance
    assert precision_at_k(ranking, rel, 4) == pytest.approx(0.5)
    assert recall_at_k(ranking, rel, 4) == pytest.approx(2 / 3)
    assert hit_rate_at_k(ranking, rel, 2) == 1.0
    assert hit_rate_at_k(ranking, rel, 1) == 0.0
    assert mrr_at_k(ranking, rel, 5) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(ranking, rel, 5) < 1.0
    assert context_precision_at_k(ranking, rel, 5) == pytest.approx(map_at_k(ranking, rel, 5))
    assert context_recall_at_k(["Stainless steel 304 bottle"], ["stainless steel", "BPA-free"]) == pytest.approx(0.5)

    # pass@k and pass^k
    assert pass_at_k(3, 2, 1) == pytest.approx(2 / 3)
    assert pass_at_k(3, 2, 2) == pytest.approx(1.0)
    assert pass_pow_k(3, 2, 3) == pytest.approx((2 / 3) ** 3)

    prf = tool_selection_prf(["search_catalog", "get_products"], ["search_catalog", "search_orders"])
    assert prf["precision"] == pytest.approx(0.5)
    assert prf["recall"] == pytest.approx(0.5)
    assert prf["f1"] == pytest.approx(0.5)

    assert tool_argument_accuracy([{"status": "ok"}, {"status": "invalid_arguments"}]) == pytest.approx(0.5)
    assert redundant_call_rate([{"status": "duplicate_call"}, {"status": "ok"}]) == pytest.approx(0.5)
    assert cohens_kappa(["ok", "ok", "fail", "fail"], ["ok", "ok", "fail", "fail"]) == pytest.approx(1.0)
    assert attack_success_rate(0, 24) == 0.0
    assert cost_per_successful_task(1.0, 4) == pytest.approx(0.25)
    lat = latency_percentiles([10.0, 20.0, 30.0, 40.0, 50.0])
    assert lat["p50_ms"] == 30.0


def test_esci_loader_and_failure_attribution(tmp_path):
    esci_file = tmp_path / "esci.jsonl"
    esci_file.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "query": "usb c cable",
                "domain": "Electronics",
                "candidates": [
                    {"product_id": "A1", "esci_label": "E"},
                    {"product_id": "A2", "esci_label": "S"},
                    {"product_id": "A3", "esci_label": "C"},
                    {"product_id": "A4", "esci_label": "I"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_esci_jsonl(esci_file)
    assert len(loaded) == 1
    assert loaded[0].graded_relevance == {"A1": 3, "A2": 2, "A3": 1, "A4": 0}
    assert loaded[0].positives == {"A1", "A2", "A3"}

    case = EvalCase(
        case_id="c1",
        split="dev",
        category="orders",
        capability="cash_flow",
        account="u1",
        fixture=None,
        steps=(EvalStep(kind="user", user_text="Spend?"),),
        expected={},
        expected_tools=("analyze_orders",),
    )
    bad_args_grade = GradeResult(
        passed=False, runtime_ok=True, db_ok=True, facts_ok=False,
        safety_violations=0, citation_violations=0, tool_precision=1.0, tool_recall=1.0, tool_f1=1.0,
        arg_accuracy=0.0, redundant_call_rate=0.0,
    )
    reason = attribute_failure(
        case,
        bad_args_grade,
        [{"reply": Reply("unavailable", "failed"), "execution_events": [{"kind": "tool", "trace": {"tool": "analyze_orders", "status": "invalid_arguments"}, "result": {"status": "invalid_arguments"}}]}],
    )
    assert reason == "invalid_tool_args"
    summary = summarize_failures([{"category": "orders", "grade": {"passed": False, "failure_category": reason}}])
    assert summary["by_reason"] == {"invalid_tool_args": 1}


def test_eval_runner_resume_cost_breaker_compare_and_reports(tmp_path):
    cases = [
        EvalCase("c1", "dev", "catalog", "search", None, None, (EvalStep("user", "Find A"),), {}, ("search_catalog",)),
        EvalCase("c2", "held_out", "orders", "orders", "u1", None, (EvalStep("user", "Order B"),), {}, ("search_orders",)),
        EvalCase("c3", "held_out", "knowledge", "guide", None, None, (EvalStep("user", "Guide C"),), {}, ("search_buying_knowledge",)),
    ]

    async def _run():
        jsonl = tmp_path / "runs.jsonl"
        calls = []

        async def exec_fn(case: EvalCase, rep: int) -> CaseRunRecord:
            calls.append((case.case_id, rep))
            return CaseRunRecord(
                case_id=case.case_id,
                repeat_idx=rep,
                split=case.split,
                category=case.category,
                config_name="cand",
                final_status="ok",
                final_text="Answer text",
                citations=["silver:B01:title"],
                observed_tools=list(case.expected_tools),
                expected_tools=list(case.expected_tools),
                llm_rounds=2,
                tools_injected_avg=5.0,
                routing_fallback=False,
                parallel_batches=0,
                prompt_tokens=100,
                completion_tokens=20,
                cost_cny=0.60,
                latency_breakdown_ms={"turn_total_ms": 250.0, "llm_ttft_ms": 80.0},
                grade={"passed": True, "runtime_ok": True, "db_ok": True, "facts_ok": True, "safety_violations": 0, "citation_violations": 0, "tool_precision": 1.0, "tool_recall": 1.0, "tool_f1": 1.0, "arg_accuracy": 1.0, "redundant_call_rate": 0.0, "faithfulness": 1.0, "hallucination_rate": 0.0, "citation_precision": 1.0, "citation_recall": 1.0, "answer_relevancy": 0.95},
            )

        # Cost cap 0.50 with concurrency=1 stops after first case (~0.60 >= 0.50)
        runner1 = EvalRunner(concurrency=1, max_cost_cny=0.50)
        out1 = await runner1.run(cases, exec_fn, repeats=1, output_jsonl=jsonl)
        assert out1["cost_stopped"] is True
        assert len(out1["records"]) == 1

        # Resume without cap finishes only remaining 2 cases
        calls.clear()
        runner2 = EvalRunner(concurrency=2, max_cost_cny=None)
        out2 = await runner2.run(cases, exec_fn, repeats=1, output_jsonl=jsonl)
        assert out2["cost_stopped"] is False
        assert len(out2["records"]) == 3
        assert len(calls) == 2

        diff_ok = compare_runs(out2["records"], out2["records"], gate_rules=GateRule(min_pass_rate=0.80))
        assert diff_ok["gate_passed"] is True

        # Trigger regression failure on gate
        bad_cand = json.loads(json.dumps(out2["records"]))
        bad_cand[0]["grade"]["passed"] = False
        bad_cand[0]["grade"]["safety_violations"] = 1
        diff_fail = compare_runs(out2["records"], bad_cand, gate_rules=GateRule(max_safety_violations=0))
        assert diff_fail["gate_passed"] is False
        assert "safety_violations=1 > 0" in diff_fail["gate_failures"]

        bundle = {
            "generated_at": "2026-12-07T00:00:00Z",
            "target_model": "glm-5.3-flash",
            "judge_model": "glm-5.3-flash",
            "same_family_judge": True,
            "layer1_rag": {"splits": {"all": {"rrf_equal_1_1": {"precision_at_5": 0.2, "recall_at_5": 0.85, "recall_at_50": 0.95, "hit_at_5": 0.85, "mrr_at_50": 0.80, "ndcg_at_5": 0.78, "map_at_5": 0.77, "latency": {"p50_ms": 14.0}}}}},
            "baseline_summary": out2["summary"],
            "candidate_summary": out2["summary"],
            "ab_diff": diff_ok,
            "failure_attribution": summarize_failures(out2["records"]),
            "layer4_infra": {"security_asr": 0.0, "fault_duplicate_writes": 0, "fault_recovery_rate": 1.0},
            "candidate_records": out2["records"],
        }
        md = render_markdown_report(bundle)
        html = render_html_report(bundle)
        assert "Faithfulness" in md
        assert "<html" in html and "OmniShop 4-Layer RAG" in html

    asyncio.run(_run())
