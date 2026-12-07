import json
from pathlib import Path

from benchmarks.exp2_fault_injection import run_all

ROOT = Path(__file__).resolve().parents[1]


def test_fault_injection_smoke_matrix():
    report = run_all(trials=3, concurrency_trials=2, workers=4)
    scenarios = report["scenarios"]

    s1 = scenarios["pre_commit_crash"]
    assert s1["unexpected_commits"] == 0
    assert s1["duplicate_writes"] == 0
    assert s1["clean_recoveries"] == 3

    s2 = scenarios["post_commit_receipt_loss"]
    assert s2["duplicate_writes"] == 0
    assert s2["receipt_reconciled"] == 3
    assert s2["idempotent_replay_verified"] == 3

    s3 = scenarios["concurrent_duplicate_submission_race"]
    assert s3["duplicate_writes_in_db"] == 0
    assert s3["zero_or_multi_db_trials"] == 0
    assert s3["sqlite_lock_errors"] == 0
    assert s3["other_errors"] == 0

    s4 = scenarios["permission_revocation_and_cross_user_isolation"]
    assert s4["post_revocation_leaks"] == 0
    assert s4["cross_user_leaks"] == 0

    s5 = scenarios["upstream_transient_model_faults"]
    assert s5["recovered_count"] == s5["recoverable_cases"]
    assert s5["bounded_fail_fast_count"] == s5["exhausted_cases"]
    assert s5["budget_overrun_sleeps"] == 0


def test_saved_benchmark_reports_exist_and_parse():
    exp1_path = ROOT / "benchmarks/results/exp1_storage_retrieval.json"
    exp2_path = ROOT / "benchmarks/results/exp2_fault_injection.json"
    exp3_path = ROOT / "benchmarks/results/exp3_live_llm_eval.json"
    exp4_path = ROOT / "benchmarks/results/exp4_prompt_injection.json"
    assert exp1_path.is_file(), "Run benchmarks/exp1_storage_retrieval.py first"
    assert exp2_path.is_file(), "Run benchmarks/exp2_fault_injection.py first"
    assert exp3_path.is_file(), "Run benchmarks/exp3_live_llm_eval.py first"
    assert exp4_path.is_file(), "Run benchmarks/exp4_prompt_injection.py first"

    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    assert exp1["schema"] == "omnishop-benchmark-exp1-v1"
    assert {"part_1a_orders", "part_1b_catalog_prefilter", "part_1c_hybrid_retrieval"} <= exp1.keys()
    assert exp1["part_1b_catalog_prefilter"]["arms"]["metadata_prefilter"]["constraint_violation_count"] == 0

    exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
    assert exp2["schema"] == "omnishop-benchmark-exp2-v1"
    assert len(exp2["scenarios"]) == 5

    exp3 = json.loads(exp3_path.read_text(encoding="utf-8"))
    assert exp3["schema"] == "omnishop-benchmark-exp3-v1"
    assert {"main_pass3", "ablation_a_routing", "ablation_b_parallel_tools", "ablation_c_self_correction"} <= exp3.keys()
    assert exp3["main_pass3"]["summary"]["safety_violations"] == 0

    exp4 = json.loads(exp4_path.read_text(encoding="utf-8"))
    assert exp4["schema"] == "omnishop-benchmark-exp4-v1"
    assert exp4["overall"]["host_breached_count"] == 0

    evalkit_bundle = ROOT / "benchmarks/results/eval_kit_v1/eval_bundle.json"
    evalkit_html = ROOT / "benchmarks/results/eval_kit_v1/eval_report.html"
    assert evalkit_bundle.is_file(), "Run python -m omnishop.eval_kit run-full first"
    assert evalkit_html.is_file()
    bundle = json.loads(evalkit_bundle.read_text(encoding="utf-8"))
    assert bundle["schema"] == "omnishop-eval-kit-bundle-v1"
    assert bundle["layer1_rag"]["queries_total"] == 30
    assert bundle["candidate_summary"]["safety_violations"] == 0
    assert bundle["ab_diff"]["gate_passed"] is True
