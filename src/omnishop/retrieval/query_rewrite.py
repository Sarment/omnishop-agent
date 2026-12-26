"""Domain-agnostic retrieval query rewriting, negation parsing, and multi-query RRF fusion."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from omnishop.retrieval.hybrid import reciprocal_rank_fusion
from omnishop.runtime.env import read_env_value

_UNIT_GLUE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mm|cm|in|inch|inches|ft|oz|ml|gb|tb|mb|mah|hz|v|w)\b", re.I)
_COMPOUND_RE = re.compile(r"\b(usbc|wifi|bluetooth|smartwatch|waterprof|lense|chargers|headfone|earbudz)\b", re.I)
# High-frequency e-commerce spec & compound-token normalization table (zero-latency lexical pre-pass;
# open-vocabulary typos and bilingual paraphrases are handled by dense embeddings or LLMQueryRewriter).
_TYPO_MAP = {
    "usbc": "usb c",
    "lense": "lens",
    "blutooth": "bluetooth",
    "wireles": "wireless",
    "waterprof": "waterproof",
    "headfone": "headphone",
    "earbudz": "earbuds",
}
_NEG_CLAUSE_RE = re.compile(
    r"\b(?:without|w/o|not\s+including|excluding|except|minus|instead\s+of|no)\s+([a-z0-9][a-z0-9\s\-/]{1,40})",
    re.I,
)
_NON_PREFIX_RE = re.compile(r"\bnon[-\s]+([a-z0-9]+)\b", re.I)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "for", "of", "to", "in", "on", "with", "that", "which", "my", "me",
        "i", "need", "want", "find", "looking", "best", "good", "please", "home", "use",
    }
)


@dataclass(frozen=True)
class RewriteResult:
    """Structured decomposition of a noisy or multi-constraint user search query."""

    original: str
    positive_query: str
    core_query: str
    expanded_queries: tuple[str, ...]
    excluded_terms: tuple[str, ...]
    bilingual_translated: bool = False


class DeterministicQueryNormalizer:
    """Zero-latency lexical normalizer, unit splitter, negation parser, and core compressor."""

    def rewrite(self, query: str) -> RewriteResult:
        raw = " ".join((query or "").split())
        if not raw:
            return RewriteResult(original="", positive_query="", core_query="", expanded_queries=(), excluded_terms=())

        normalized = _COMPOUND_RE.sub(lambda m: _TYPO_MAP.get(m.group(1).lower(), m.group(1)), raw)
        normalized = _UNIT_GLUE_RE.sub(lambda m: f"{m.group(1)} {m.group(2).lower()}", normalized)

        excluded: list[str] = []
        pos = normalized

        # Extract negative/exclusion tail phrases so lexical retrieval doesn't boost excluded terms.
        for match in _NEG_CLAUSE_RE.finditer(normalized):
            tail = match.group(1).strip(" ,.;:!?")
            if tail:
                # Truncate excluded phrase at logical conjunctions if long
                tail_clean = re.split(r"\b(?:and|or|under|below|for)\b", tail, maxsplit=1, flags=re.I)[0].strip()
                if tail_clean and len(tail_clean.split()) <= 5:
                    excluded.append(tail_clean.lower())
        if excluded:
            pos = _NEG_CLAUSE_RE.sub(" ", pos)
            pos = " ".join(pos.split()).strip(" ,.;:!?")

        for m in _NON_PREFIX_RE.finditer(normalized):
            term = m.group(1).lower()
            if term not in {"stick", "slip", "toxic", "woven"}:
                # Keep positive adjectives like non-stick / non-slip in positive_query; only note generic negations.
                pass

        if not pos:
            pos = normalized

        # Build compact core query (drop filler words for >= 5 token queries)
        pos_tokens = [tok for tok in re.findall(r"[A-Za-z0-9]+", pos) if tok.lower() not in _STOPWORDS]
        core = " ".join(pos_tokens) if pos_tokens else pos

        # Unit-glued vs space-separated variant (e.g., "48 mm" <-> "48mm") for exact BM25 matching
        alt_glued = _UNIT_GLUE_RE.sub(lambda m: f"{m.group(1)}{m.group(2).lower()}", pos)
        variants = []
        for cand in (alt_glued, core):
            c = " ".join(cand.split())
            if c and c.lower() != pos.lower() and c.lower() != raw.lower() and c not in variants:
                variants.append(c)

        return RewriteResult(
            original=raw,
            positive_query=pos,
            core_query=core,
            expanded_queries=tuple(variants),
            excluded_terms=tuple(dict.fromkeys(excluded)),
        )


class LLMQueryRewriter:
    """Optional cached bilingual & semantic query expander using GLM chat completions."""

    DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    def __init__(self, *, api_key: str, base_url: str = DEFAULT_BASE_URL, model: str = "glm-5.3-flash", cache_path: Path | None = None):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, Any]] = {}
        if cache_path and cache_path.is_file():
            self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self._normalizer = DeterministicQueryNormalizer()

    @classmethod
    def from_env(cls, root: Path, *, cache_path: Path | None = None) -> LLMQueryRewriter | None:
        key = os.environ.get("GLM_API_KEY") or read_env_value(Path(root) / ".env", "GLM_API_KEY")
        if not key:
            return None
        return cls(api_key=key, cache_path=cache_path)

    def rewrite(self, query: str) -> RewriteResult:
        det = self._normalizer.rewrite(query)
        if not det.original:
            return det
        cached = self._cache.get(det.original)
        if cached is None:
            import httpx

            prompt = (
                "Rewrite this shopping search query into clean English catalog keywords.\n"
                "Return strict JSON: "
                '{"positive_query":"...","core_query":"...","expanded_queries":["...","..."],"excluded_terms":["..."],"translated":false}.\n'
                f"Query: {det.original}"
            )
            resp = httpx.post(
                self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.0,
                    "max_tokens": 220,
                    "reasoning_effort": "low",
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            cached = json.loads(resp.json()["choices"][0]["message"]["content"])
            self._cache[det.original] = cached
            if self.cache_path is not None:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        pos = str(cached.get("positive_query") or det.positive_query).strip()
        core = str(cached.get("core_query") or det.core_query).strip()
        exps = tuple(str(x).strip() for x in (cached.get("expanded_queries") or ()) if str(x).strip())[:3]
        excl = tuple(dict.fromkeys([*det.excluded_terms, *(str(x).lower().strip() for x in (cached.get("excluded_terms") or ()) if str(x).strip())]))
        return RewriteResult(
            original=det.original,
            positive_query=pos,
            core_query=core,
            expanded_queries=exps or det.expanded_queries,
            excluded_terms=excl,
            bilingual_translated=bool(cached.get("translated")),
        )


def _mentions_excluded_positively(doc_text: str, term: str) -> bool:
    """Return True if doc advertises the excluded term without a negation prefix like 'no <term>'."""
    lower = doc_text.lower()
    pattern = re.compile(r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)")
    for m in pattern.finditer(lower):
        prefix = lower[max(0, m.start() - 18) : m.start()]
        if re.search(r"\b(?:without|no|not|non|free|minus|w/o)\s*$", prefix):
            continue
        return True
    return False


def multi_query_rrf_search(
    query: str,
    search_fn: Callable[[str, int], Sequence[str]],
    *,
    doc_text_fn: Callable[[str], str] | None = None,
    rewriter: Any = None,
    limit: int = 50,
    rank_constant: int = 60,
    exclusion_penalty: float = 0.45,
) -> tuple[list[str], RewriteResult]:
    """Run negation-aware multi-query expansion + weighted RRF + exclusion demotion."""
    rw_engine = rewriter or DeterministicQueryNormalizer()
    rw = rw_engine.rewrite(query)

    # Deduplicated weighted query variants: positive_query gets top weight
    weighted_queries: list[tuple[str, float]] = []
    seen_q: set[str] = set()
    candidates = [
        (rw.positive_query, 1.0),
        (rw.original, 0.55),
        (rw.core_query, 0.65),
        *((eq, 0.50) for eq in rw.expanded_queries),
    ]
    for qtext, w in candidates:
        q_clean = " ".join((qtext or "").split())
        if q_clean and q_clean.lower() not in seen_q:
            seen_q.add(q_clean.lower())
            weighted_queries.append((q_clean, w))

    if not weighted_queries:
        return [], rw

    scores: dict[str, float] = defaultdict(float)
    for q_variant, weight in weighted_queries:
        ranking = list(search_fn(q_variant, limit))
        for rank, pid in enumerate(ranking, 1):
            scores[pid] += weight / (rank_constant + rank)

    if rw.excluded_terms and doc_text_fn is not None:
        factor = max(0.05, 1.0 - float(exclusion_penalty))
        for pid in list(scores):
            txt = doc_text_fn(pid) or ""
            if txt and any(_mentions_excluded_positively(txt, term) for term in rw.excluded_terms):
                scores[pid] *= factor

    ordered = [pid for pid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]
    return ordered, rw
