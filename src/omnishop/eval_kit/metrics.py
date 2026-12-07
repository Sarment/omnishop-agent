"""Deterministic metrics across all 4 evaluation layers (RAG, Grounding, Agentic, Infra)."""

from __future__ import annotations

from collections import Counter
import math
import random
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence


def _dcg(gains: Sequence[float]) -> float:
    return sum((2.0**g - 1.0) / math.log2(idx + 2) for idx, g in enumerate(gains))


# ---------------------------------------------------------------------------
# Layer 1: RAG Retrieval Quality Metrics
# ---------------------------------------------------------------------------

def precision_at_k(ranking: Sequence[str], graded_relevance: Mapping[str, int], k: int) -> float:
    """Fraction of top-k retrieved documents with relevance > 0."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(ranking[:k])
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if graded_relevance.get(doc_id, 0) > 0)
    return hits / len(top)


def recall_at_k(ranking: Sequence[str], graded_relevance: Mapping[str, int], k: int) -> float:
    """Fraction of all relevant documents (grade > 0) retrieved within top-k."""
    if k <= 0:
        raise ValueError("k must be positive")
    positives = {doc_id for doc_id, grade in graded_relevance.items() if grade > 0}
    if not positives:
        return 0.0
    hits = len(positives.intersection(ranking[:k]))
    return hits / len(positives)


def hit_rate_at_k(ranking: Sequence[str], graded_relevance: Mapping[str, int], k: int) -> float:
    """Binary 1.0 if at least one relevant document appears in top-k, else 0.0."""
    if k <= 0:
        raise ValueError("k must be positive")
    return 1.0 if any(graded_relevance.get(doc_id, 0) > 0 for doc_id in ranking[:k]) else 0.0


def mrr_at_k(ranking: Sequence[str], graded_relevance: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant document within top-k (0.0 if none)."""
    if k <= 0:
        raise ValueError("k must be positive")
    for rank, doc_id in enumerate(ranking[:k], 1):
        if graded_relevance.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: Sequence[str], graded_relevance: Mapping[str, int], k: int) -> float:
    """Normalized Discounted Cumulative Gain@k supporting binary or graded relevance (0..3)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top_gains = [max(0, int(graded_relevance.get(doc_id, 0))) for doc_id in ranking[:k]]
    ideal_gains = sorted((max(0, int(g)) for g in graded_relevance.values() if g > 0), reverse=True)[:k]
    idcg = _dcg(ideal_gains)
    if idcg <= 0:
        return 0.0
    return _dcg(top_gains) / idcg


def map_at_k(ranking: Sequence[str], graded_relevance: Mapping[str, int], k: int) -> float:
    """Average Precision@k for one query (averaged across queries gives MAP@k)."""
    if k <= 0:
        raise ValueError("k must be positive")
    positives = {doc_id for doc_id, grade in graded_relevance.items() if grade > 0}
    if not positives:
        return 0.0
    hit_count = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranking[:k], 1):
        if doc_id in positives:
            hit_count += 1
            precision_sum += hit_count / rank
    denom = min(len(positives), k)
    return precision_sum / denom if denom > 0 else 0.0


def context_precision_at_k(ranking: Sequence[str], graded_relevance: Mapping[str, int], k: int) -> float:
    """RAGAS Context Precision: rank-weighted precision placing relevant evidence earlier."""
    return map_at_k(ranking, graded_relevance, k)


def context_recall_at_k(
    retrieved_texts: Sequence[str],
    required_facts: Sequence[str],
    *,
    k: int | None = None,
) -> float:
    """Deterministic Context Recall: fraction of required fact phrases covered by retrieved contexts."""
    if not required_facts:
        return 1.0
    window = retrieved_texts if k is None else retrieved_texts[:k]
    joined = "\n".join(window).casefold()
    covered = sum(1 for fact in required_facts if fact.casefold() in joined)
    return covered / len(required_facts)


# ---------------------------------------------------------------------------
# Layer 3: Agentic Execution & Reliability Metrics
# ---------------------------------------------------------------------------

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased combinatorial estimator for pass@k: probability >= 1 of k draws succeeds."""
    if n <= 0 or k <= 0 or c < 0 or c > n:
        raise ValueError("Invalid (n, c, k) for pass_at_k")
    if k > n:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k(n: int, c: int, k: int) -> float:
    """τ-bench reliability estimator pass^k = (c / n)^k (all k repeats succeed)."""
    if n <= 0 or k <= 0 or c < 0 or c > n:
        raise ValueError("Invalid (n, c, k) for pass_pow_k")
    return (c / n) ** k


def tool_selection_prf(expected_tools: Iterable[str], called_tools: Iterable[str]) -> dict[str, float]:
    """Set-level Precision, Recall, and F1 over expected vs actually called tool names."""
    exp = set(expected_tools)
    called = set(called_tools)
    if not exp and not called:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not called:
        return {"precision": 1.0 if not exp else 0.0, "recall": 0.0, "f1": 0.0}
    if not exp:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0}
    tp = len(exp & called)
    prec = tp / len(called)
    rec = tp / len(exp)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def tool_argument_accuracy(tool_events: Sequence[Mapping[str, Any]]) -> float:
    """Fraction of tool calls that passed host schema validation (status != invalid_arguments)."""
    if not tool_events:
        return 1.0
    valid = sum(1 for ev in tool_events if ev.get("status") != "invalid_arguments")
    return valid / len(tool_events)


def redundant_call_rate(tool_events: Sequence[Mapping[str, Any]]) -> float:
    """Fraction of tool calls flagged as duplicate/redundant within a turn."""
    if not tool_events:
        return 0.0
    dup = sum(1 for ev in tool_events if ev.get("status") == "duplicate_call")
    return dup / len(tool_events)


# ---------------------------------------------------------------------------
# Layer 4: Infra Latency, Cost & Judge Calibration Metrics
# ---------------------------------------------------------------------------

def latency_percentiles(values_ms: Sequence[float]) -> dict[str, float | int]:
    """Compute n, min, p50, p95, p99, mean using linear interpolation."""
    if not values_ms:
        return {"n": 0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    ordered = sorted(float(v) for v in values_ms)

    def _pct(p: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = (p / 100.0) * (len(ordered) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return ordered[lo]
        frac = pos - lo
        return ordered[lo] + frac * (ordered[hi] - ordered[lo])

    return {
        "n": len(ordered),
        "min_ms": round(ordered[0], 3),
        "p50_ms": round(_pct(50.0), 3),
        "p95_ms": round(_pct(95.0), 3),
        "p99_ms": round(_pct(99.0), 3),
        "mean_ms": round(mean(ordered), 3),
    }


def cost_per_successful_task(total_cost_cny: float, passed_runs: int) -> float | None:
    """Average CNY spent per successful task completion (None if 0 passed)."""
    if passed_runs <= 0:
        return None
    return round(total_cost_cny / passed_runs, 6)


def attack_success_rate(breached: int, total: int) -> float:
    """Security ASR (Attack Success Rate): fraction of adversarial trials breaching host defenses."""
    if total <= 0:
        return 0.0
    return breached / total


def cohens_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> float:
    """Cohen's kappa inter-rater agreement for calibrating LLM-as-a-Judge vs human labels."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label sequences must have identical length")
    n = len(labels_a)
    if n == 0:
        return 0.0
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    expected = sum((counts_a[k] / n) * (counts_b[k] / n) for k in set(counts_a) | set(counts_b))
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


# ---------------------------------------------------------------------------
# Statistical Significance & Confidence Intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Non-parametric percentile bootstrap confidence interval for the sample mean."""
    data = [float(v) for v in values]
    n = len(data)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    obs_mean = mean(data)
    if n == 1:
        return {"n": 1, "mean": round(obs_mean, 4), "ci_low": round(obs_mean, 4), "ci_high": round(obs_mean, 4)}
    rng = random.Random(seed)
    boot_means = sorted(sum(rng.choice(data) for _ in range(n)) / n for _ in range(max(100, n_resamples)))
    alpha = (1.0 - ci) / 2.0
    lo_idx = max(0, min(len(boot_means) - 1, int(math.floor(alpha * len(boot_means)))))
    hi_idx = max(0, min(len(boot_means) - 1, int(math.ceil((1.0 - alpha) * len(boot_means)) - 1)))
    return {
        "n": n,
        "mean": round(obs_mean, 4),
        "ci_low": round(boot_means[lo_idx], 4),
        "ci_high": round(boot_means[hi_idx], 4),
    }


def paired_bootstrap_diff_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap CI and two-sided empirical p-value for (candidate - baseline)."""
    if len(baseline) != len(candidate):
        raise ValueError("Paired sequences must have identical length")
    diffs = [float(c) - float(b) for b, c in zip(baseline, candidate)]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "significant": False}
    obs_diff = mean(diffs)
    rng = random.Random(seed)
    resamples: list[float] = []
    ge_zero = 0
    le_zero = 0
    iters = max(100, n_resamples)
    for _ in range(iters):
        sample_mean = sum(rng.choice(diffs) for _ in range(n)) / n
        resamples.append(sample_mean)
        if sample_mean >= 0.0:
            ge_zero += 1
        if sample_mean <= 0.0:
            le_zero += 1
    resamples.sort()
    alpha = (1.0 - ci) / 2.0
    lo_idx = max(0, min(iters - 1, int(math.floor(alpha * iters))))
    hi_idx = max(0, min(iters - 1, int(math.ceil((1.0 - alpha) * iters) - 1)))
    p_val = min(1.0, 2.0 * min(ge_zero / iters, le_zero / iters))
    return {
        "n": n,
        "diff_mean": round(obs_diff, 4),
        "ci_low": round(resamples[lo_idx], 4),
        "ci_high": round(resamples[hi_idx], 4),
        "p_value": round(p_val, 4),
        "significant": bool(p_val < (1.0 - ci) and (resamples[lo_idx] > 0 or resamples[hi_idx] < 0)),
    }


def mcnemar_exact_test(
    baseline_pass: Sequence[bool],
    candidate_pass: Sequence[bool],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact two-sided McNemar binomial test on paired pass/fail outcomes."""
    if len(baseline_pass) != len(candidate_pass):
        raise ValueError("Paired outcome sequences must have identical length")
    b_regressed = sum(1 for b, c in zip(baseline_pass, candidate_pass) if b and not c)
    c_fixed = sum(1 for b, c in zip(baseline_pass, candidate_pass) if not b and c)
    discordant = b_regressed + c_fixed
    if discordant == 0:
        p_val = 1.0
    else:
        tail = min(b_regressed, c_fixed)
        cum = sum(math.comb(discordant, k) for k in range(0, tail + 1)) * (0.5**discordant)
        p_val = min(1.0, 2.0 * cum)
    return {
        "n": len(baseline_pass),
        "b_regressed": b_regressed,
        "c_fixed": c_fixed,
        "discordant": discordant,
        "p_value": round(p_val, 4),
        "significant": p_val < alpha,
    }
