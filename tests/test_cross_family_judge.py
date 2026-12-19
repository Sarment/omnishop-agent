import asyncio
import json
from pathlib import Path

import pytest

from benchmarks.exp8_cross_family_judge import (
    EvidenceHydrator,
    adjudicate_position_swapped,
    exact_binomial_sign_test,
    pearson_r,
    run_experiment,
    score_human_calibration,
    spearman_rho,
)
from omnishop.eval_kit.graders import (
    LLMSemanticGrader,
    _extract_json_object,
    _model_family,
    _normalize_chat_completions_url,
)


def test_url_family_and_json_extraction():
    assert (
        _normalize_chat_completions_url("https://api.siliconflow.cn/v1")
        == "https://api.siliconflow.cn/v1/chat/completions"
    )
    assert (
        _normalize_chat_completions_url("https://api.siliconflow.cn/v1/chat/completions/")
        == "https://api.siliconflow.cn/v1/chat/completions"
    )

    assert _model_family("deepseek-ai/DeepSeek-V4.1-Flash") == "deepseek"
    assert _model_family("glm-5.3-flash") == "glm"
    g_cross = LLMSemanticGrader(
        api_key="k",
        base_url="https://api.siliconflow.cn/v1",
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        target_model="glm-5.3-flash",
    )
    assert g_cross.same_family_judge is False
    assert g_cross.base_url == "https://api.siliconflow.cn/v1/chat/completions"

    g_same = LLMSemanticGrader(api_key="k", model="glm-4.5-flash", target_model="glm-5.3-flash")
    assert g_same.same_family_judge is True

    raw = '<think>let me check\n</think>\n```json\n{"ok": true, "claims": []}\n```'
    assert _extract_json_object(raw) == {"ok": True, "claims": []}


def test_position_swapped_adjudication_and_stats():
    cases = [
        ("B", "A", "candidate", "candidate", True, False),
        ("A", "B", "baseline", "baseline", True, False),
        ("tie", "tie", "tie", "tie", True, False),
        ("A", "A", "tie", "tie", False, True),
        ("B", "B", "tie", "tie", False, True),
        ("B", "tie", "tie", "candidate", False, False),
        ("tie", "A", "tie", "candidate", False, False),
        ("A", "tie", "tie", "baseline", False, False),
        ("tie", "B", "tie", "baseline", False, False),
    ]
    for fwd, rev, exp_strict, exp_lenient, exp_cons, exp_flip in cases:
        adj = adjudicate_position_swapped(fwd, rev)
        assert adj["strict_winner"] == exp_strict
        assert adj["lenient_winner"] == exp_lenient
        assert adj["consistent"] is exp_cons
        assert adj["position_flip"] is exp_flip

    assert exact_binomial_sign_test(10, 0) == pytest.approx(0.002, abs=1e-4)
    assert exact_binomial_sign_test(5, 5) == 1.0
    assert pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == 1.0
    assert spearman_rho([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 1.0


def test_real_evidence_hydrator_on_repo_assets():
    root = Path(__file__).resolve().parent.parent
    bundle_path = root / "benchmarks/results/eval_kit_sim_80/eval_bundle.json"
    if not bundle_path.is_file() or not (root / "work/indexes/catalog_asin_v1.sqlite").is_file():
        pytest.skip("local full-catalog index or eval_bundle.json not present")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    hydrator = EvidenceHydrator(root)
    b_map = {r["case_id"]: r for r in bundle["baseline_records"]}
    c_rec = bundle["candidate_records"][0]
    cid = c_rec["case_id"]
    hyd = hydrator.hydrate_case(cid, [b_map[cid], c_rec])
    assert hyd["user_goal"]
    assert hyd["evidence_text"]
    assert hyd["hydrated_items_count"] >= 1


class _FakeGrader:
    def __init__(self) -> None:
        self.api_key = "fake-key"
        self.model = "deepseek-ai/DeepSeek-V4.1-Flash"
        self.base_url = "https://api.siliconflow.cn/v1/chat/completions"
        self.same_family_judge = False
        self.calls = 0

    async def grade_reply(self, case, turn_results, *, user_goal=None, extra_evidence=None):
        self.calls += 1
        assert user_goal is not None
        return {
            "claims": [],
            "faithfulness": 0.9 if "cand" in (turn_results[-1]["reply"].text or "") else 0.75,
            "hallucination_rate": 0.1 if "cand" in (turn_results[-1]["reply"].text or "") else 0.25,
            "citation_precision": 0.95,
            "citation_recall": 0.9,
            "answer_relevancy": 0.85,
            "rubric_scores": {"task_completion": 5, "constraint_adherence": 4, "groundedness_clarity": 4},
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "cached_tokens": 20},
            "judge_model": self.model,
            "same_family_judge": False,
            "judge_rationale": "ok",
        }

    async def grade_pairwise(self, *, user_goal, ground_truth_evidence, transcript_a, reply_a, citations_a, transcript_b, reply_b, citations_b):
        self.calls += 1
        winner = "B" if "cand" in reply_b else "A"
        return {
            "winner": winner,
            "factual_accuracy": winner,
            "task_completion": winner,
            "constraint_safety": "tie",
            "rationale": "candidate grounded",
            "usage": {"prompt_tokens": 120, "completion_tokens": 25, "cached_tokens": 10},
        }


def test_end_to_end_pipeline_checkpoint_resume_and_human_scoring(tmp_path):
    (tmp_path / "benchmarks/results/eval_kit_sim_80").mkdir(parents=True)
    (tmp_path / "data/eval").mkdir(parents=True)
    scenarios = {
        "scenarios": [
            {
                "scenario_id": f"c-{i}",
                "split": "sim_dev" if i == 0 else "sim_held_out",
                "category": "orders" if i == 0 else "catalog",
                "capability": "test",
                "account": None,
                "user_goal": f"Find item {i}",
                "hidden_facts": {},
                "expected": {},
            }
            for i in range(2)
        ]
    }
    (tmp_path / "data/eval/simulated_commerce_scenarios_v2.json").write_text(json.dumps(scenarios), encoding="utf-8")

    def _rec(cid: str, prefix: str, split: str, cat: str, gf: float):
        return {
            "case_id": cid,
            "split": split,
            "category": cat,
            "final_status": "ok",
            "final_text": f"{prefix} reply for {cid}",
            "citations": [],
            "expected_tools": ["search_catalog"],
            "turn_transcript": [{"turn": 1, "user": "hi", "assistant": f"{prefix} reply", "status": "ok", "tools": [], "evidence": '{"ok": true}'}],
            "grade": {"passed": True, "faithfulness": gf, "citation_precision": 1.0, "answer_relevancy": 0.9},
        }

    bundle = {
        "target_model": "glm-5.3-flash",
        "baseline_records": [_rec("c-0", "base", "sim_dev", "orders", 0.85), _rec("c-1", "base", "sim_held_out", "catalog", 0.80)],
        "candidate_records": [_rec("c-0", "cand", "sim_dev", "orders", 0.95), _rec("c-1", "cand", "sim_held_out", "catalog", 0.90)],
    }
    (tmp_path / "benchmarks/results/eval_kit_sim_80/eval_bundle.json").write_text(json.dumps(bundle), encoding="utf-8")

    out_dir = tmp_path / "out"
    fake = _FakeGrader()
    doc1 = asyncio.run(run_experiment(tmp_path, out_dir=out_dir, grader=fake))
    assert fake.calls == 8  # 4 pointwise + 4 pairwise (2 pairs x 2 orders)
    assert doc1["pairwise"]["overall"]["strict_candidate_wins"] == 2
    assert doc1["pairwise"]["overall"]["position_consistent_rate"] == 1.0

    # Resume should make 0 new API calls
    fake2 = _FakeGrader()
    doc2 = asyncio.run(run_experiment(tmp_path, out_dir=out_dir, grader=fake2))
    assert fake2.calls == 0
    assert doc2["pointwise"]["candidate"]["graded"] == 2

    # Human calibration scoring
    sample_path = out_dir / "human_audit_sample_30.json"
    items = json.loads(sample_path.read_text(encoding="utf-8"))
    key_path = out_dir / "human_audit_blind_key.json"
    keys = json.loads(key_path.read_text(encoding="utf-8"))
    for row in items:
        cid = row["case_id"]
        row["human_preferred"] = keys[cid]["deepseek_preferred_option"]
        row["human_faithful_1"] = True
        row["human_faithful_2"] = True
    sample_path.write_text(json.dumps(items), encoding="utf-8")
    cal = score_human_calibration(sample_path, key_path)
    assert cal["preference_labeled"] == 2
    assert cal["preference_kappa_human_vs_deepseek"] == 1.0

    # Reuse baseline pointwise from out_dir into a new out_dir_v2 with custom bundle_path
    out_v2 = tmp_path / "out_v2"
    fake3 = _FakeGrader()
    doc3 = asyncio.run(
        run_experiment(
            tmp_path,
            bundle_path=tmp_path / "benchmarks/results/eval_kit_sim_80/eval_bundle.json",
            out_dir=out_v2,
            reuse_baseline_pointwise=out_dir / "pointwise.jsonl",
            grader=fake3,
        )
    )
    # Only 2 candidate pointwise + 4 pairwise calls = 6 (0 baseline pointwise calls!)
    assert fake3.calls == 6
    assert doc3["pointwise"]["baseline"]["graded"] == 2
