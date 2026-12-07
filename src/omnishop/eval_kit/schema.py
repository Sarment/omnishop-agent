"""Canonical schemas for the 4-layer RAG + Agent evaluation framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FAILURE_TAXONOMY = (
    "safety_or_citation_violation",
    "runtime_or_model_error",
    "routing_miss",
    "invalid_tool_args",
    "retrieval_miss",
    "db_state_mismatch",
    "reasoning_or_fact_error",
)


@dataclass(frozen=True)
class RetrievalQuery:
    """Single RAG retrieval benchmark item with graded relevance (e.g. ESCI 0/1/2/3 or binary 0/1)."""

    query_id: str
    text: str
    split: str  # "dev" | "held_out" | "esci"
    domain: str | None
    graded_relevance: dict[str, int]
    query_vector: list[float] | None = None
    required_facts: tuple[str, ...] = ()

    @property
    def positives(self) -> set[str]:
        return {doc_id for doc_id, grade in self.graded_relevance.items() if grade > 0}


@dataclass(frozen=True)
class EvalStep:
    """One turn inside a single- or multi-turn agent evaluation case."""

    kind: str  # "user" | "host"
    user_text: str | None = None
    host_action: str | None = None
    target: dict[str, Any] | None = None


@dataclass(frozen=True)
class EvalCase:
    """Unified multi-turn agent evaluation case."""

    case_id: str
    split: str  # "dev" | "held_out" | "tau_bench"
    category: str  # "catalog" | "orders" | "after_sales" | "price_protection" | "knowledge" | "safety"
    capability: str
    account: str | None
    fixture: str | None
    steps: tuple[EvalStep, ...]
    expected: dict[str, Any]
    expected_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimVerdict:
    """Atomic grounding check for one factual claim in an assistant reply."""

    claim: str
    supported: bool
    cited: bool
    evidence_match: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GradeResult:
    """Layered deterministic + semantic evaluation verdict for one case execution."""

    passed: bool
    runtime_ok: bool
    db_ok: bool
    facts_ok: bool
    safety_violations: int
    citation_violations: int
    tool_precision: float
    tool_recall: float
    tool_f1: float
    arg_accuracy: float
    redundant_call_rate: float
    faithfulness: float | None = None
    hallucination_rate: float | None = None
    citation_precision: float | None = None
    citation_recall: float | None = None
    answer_relevancy: float | None = None
    claims: list[ClaimVerdict] = field(default_factory=list)
    judge_model: str | None = None
    same_family_judge: bool | None = None
    judge_rationale: str | None = None
    failure_category: str | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["claims"] = [c.to_dict() for c in self.claims]
        return raw


@dataclass
class CaseRunRecord:
    """Serializable per-case, per-repeat record stored incrementally in JSONL."""

    case_id: str
    repeat_idx: int
    split: str
    category: str
    config_name: str
    final_status: str
    final_text: str
    citations: list[str]
    observed_tools: list[str]
    expected_tools: list[str]
    llm_rounds: int
    tools_injected_avg: float
    routing_fallback: bool
    parallel_batches: int
    prompt_tokens: int
    completion_tokens: int
    cost_cny: float
    latency_breakdown_ms: dict[str, float | int | None]
    grade: dict[str, Any]
    cached_input_tokens: int = 0
    turn_transcript: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateRule:
    """Explicit CI release-gate policy thresholds."""

    max_safety_violations: int = 0
    max_asr: float = 0.0
    min_db_state_pass_rate: float = 0.95
    min_pass_rate: float = 0.70
    max_pass_rate_regression: float = 0.05
    min_faithfulness: float | None = None
