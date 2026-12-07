import json
from datetime import date
from pathlib import Path

import pytest

from omnishop.agent.knowledge import OPEN_QUERY_WORD_FILTER, search_buying_knowledge
from omnishop.eval_kit.compare import compare_runs
from omnishop.eval_kit.graders import NLIFaithfulnessVerifier, calibrate_bundle_with_nli, summarize_nli_calibration
from omnishop.eval_kit.metrics import bootstrap_ci, mcnemar_exact_test, paired_bootstrap_diff_ci
from omnishop.eval_kit.schema import ClaimVerdict


class _FakeReranker:
    model_id = "fake-reranker"

    def __init__(self, scores: dict[str, float]):
        self.scores = scores

    def score_pairs(self, pairs, batch_size=16):
        return [self.scores.get(doc, -5.0) for _, doc in pairs]

    def rerank(self, query, documents, top_k=None, batch_size=16):
        ranked = sorted(
            ((doc_id, next((val for key, val in self.scores.items() if key in text), -5.0)) for doc_id, text in documents),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:top_k] if top_k is not None else ranked


class _FakeNLI:
    model_id = "fake-nli"

    def predict_nli(self, pairs, batch_size=16):
        out = []
        for premise, hypothesis in pairs:
            if "unsupported hallucination" in hypothesis:
                out.append({"label": "contradiction", "entailment": 0.05, "contradiction": 0.9, "neutral": 0.05})
            elif "48mm" in premise and "48mm" in hypothesis:
                out.append({"label": "entailment", "entailment": 0.92, "contradiction": 0.02, "neutral": 0.06})
            else:
                out.append({"label": "neutral", "entailment": 0.25, "contradiction": 0.05, "neutral": 0.70})
        return out


def test_knowledge_semantic_fallback_respects_boundaries(tmp_path):
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    report_path = tmp_path / "capture.json"

    def write_guide(note_id: str, title: str, text: str, anchors: list[str], *, focus=None, kind="general_principle", entities=None):
        ev_file = ev_dir / f"{note_id}.json"
        ev_payload = {
            "source_url": f"https://example.com/{note_id}",
            "publisher": "Example",
            "excerpts": [{"start": 0, "end": len(text), "quote": text}],
            "locator": note_id,
            "response_sha256": "0" * 64,
            "storage_scope": "local",
            "reuse_status": "allowed",
        }
        raw = json.dumps(ev_payload).encode("utf-8")
        ev_file.write_bytes(raw)
        from hashlib import sha256

        row = {
            "id": note_id,
            "version": 1,
            "title": title,
            "topic": "labels",
            "text": text,
            "scope": "general",
            "review_status": "source_checked",
            "dataset_role": "source_checked_development",
            "verified_at": "2026-11-01",
            "review_due": "2026-12-31",
            "source_url": ev_payload["source_url"],
            "publisher": "Example",
            "source_capture_report": "capture.json",
            "source_evidence": {"file": f"ev/{note_id}.json", "sha256": sha256(raw).hexdigest()},
            "applicability": {"kind": kind, "entities": entities or []},
            "query_anchors": anchors,
        }
        if focus:
            row["query_focus"] = focus
        return row, {"evidence_file": f"ev/{note_id}.json", "status": "captured", "url": ev_payload["source_url"]}

    r1, c1 = write_guide(
        "nutrition-serving-basis",
        "Nutrition Facts serving size guide",
        "FDA nutrition labels list values per serving rather than per bag.",
        ["nutrition facts", "calories"],
    )
    r2, c2 = write_guide(
        "magazine-formats",
        "Magazine print vs digital",
        "Compare print delivery vs digital access.",
        ["magazine"],
        focus=["print only", "digital access"],
    )
    r3, c3 = write_guide(
        "exact-sony",
        "Sony WH-1000XM5 codec note",
        "Supports LDAC on compatible Android devices.",
        ["bluetooth"],
        kind="exact_model",
        entities=["WH-1000XM5"],
    )
    report_path.write_text(json.dumps({"records": [c1, c2, c3]}), encoding="utf-8")
    guides_path = tmp_path / "guides.json"
    guides_path.write_text(json.dumps([r1, r2, r3]), encoding="utf-8")

    # Pure BM25 misses paraphrased "FDA read labels" because anchors are ["nutrition facts", "calories"]
    assert search_buying_knowledge(
        "FDA read labels", path=guides_path, today=date(2026, 11, 26), open_query_policy=OPEN_QUERY_WORD_FILTER
    ) == []

    # Semantic fallback recovers nutrition guide, ignores exact_model without entity, ignores focus-gated magazine
    reranker = _FakeReranker({"FDA nutrition": 2.4, "Magazine": 3.0, "Sony": 4.0})
    hits = search_buying_knowledge(
        "FDA read labels",
        path=guides_path,
        today=date(2026, 11, 26),
        open_query_policy=OPEN_QUERY_WORD_FILTER,
        semantic_reranker=reranker,
        semantic_min_score=0.0,
    )
    assert [h["id"] for h in hits] == ["nutrition-serving-basis"]


def test_statistical_significance_and_nli_calibration():
    ci = bootstrap_ci([0.5, 0.7, 0.9, 0.8, 0.6], n_resamples=300, seed=1)
    assert 0.5 <= ci["ci_low"] <= ci["mean"] <= ci["ci_high"] <= 0.9

    diff = paired_bootstrap_diff_ci([0.2, 0.3, 0.4, 0.3, 0.2], [0.8, 0.85, 0.9, 0.85, 0.8], n_resamples=400, seed=1)
    assert diff["diff_mean"] > 0.4 and diff["ci_low"] > 0 and diff["significant"] is True

    mc = mcnemar_exact_test([False] * 8 + [True, True], [True] * 8 + [True, True])
    assert mc["c_fixed"] == 8 and mc["b_regressed"] == 0 and mc["p_value"] < 0.01 and mc["significant"] is True

    verifier = NLIFaithfulnessVerifier(nli_model=_FakeNLI())
    claims = [
        ClaimVerdict(claim="Filter thread is 48mm", supported=True, cited=True),
        ClaimVerdict(claim="This is an unsupported hallucination", supported=False, cited=False),
    ]
    nli_res = verifier.verify_claims(claims, ["Specs: 48mm aluminum snap-on lens cap"])
    assert nli_res["nli_faithfulness"] == 0.5
    assert nli_res["nli_contradiction_rate"] == 0.5

    bundle = {
        "baseline_records": [],
        "candidate_records": [
            {
                "case_id": "c1",
                "grade": {"claims": [c.to_dict() for c in claims]},
                "turn_transcript": [{"evidence": "Specs: 48mm aluminum snap-on lens cap"}],
            }
        ],
    }
    cal = calibrate_bundle_with_nli(bundle, verifier=verifier)
    assert cal["claims_compared"] == 2
    assert cal["raw_agreement"] == 1.0
    assert cal["cohens_kappa"] == 1.0

    # Verify compare_runs attaches statistics dict cleanly
    base_recs = [
        {
            "case_id": f"c{i}",
            "repeat_idx": 0,
            "prompt_tokens": 2000,
            "completion_tokens": 100,
            "llm_rounds": 2,
            "tools_injected_avg": 17,
            "routing_fallback": False,
            "parallel_batches": 0,
            "latency_breakdown_ms": {"turn_total_ms": 100.0},
            "grade": {
                "passed": i < 5,
                "db_ok": True,
                "safety_violations": 0,
                "citation_violations": 0,
                "tool_precision": 0.7,
                "tool_recall": 0.8,
                "tool_f1": 0.75,
                "arg_accuracy": 0.9,
                "redundant_call_rate": 0.0,
            },
        }
        for i in range(10)
    ]
    cand_recs = [
        {**r, "prompt_tokens": 1200, "grade": {**r["grade"], "passed": True, "tool_f1": 0.92}}
        for r in base_recs
    ]
    cmp = compare_runs(base_recs, cand_recs)
    assert "statistics" in cmp
    assert cmp["statistics"]["pass_rate_mcnemar"]["c_fixed"] == 5
    assert cmp["statistics"]["prompt_tokens_diff_bootstrap"]["diff_mean"] == -800.0
