"""Zero-business-import bilingual token budgeting, tool compression, and prefix-cache packing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
import re
from typing import Any, Mapping, Sequence

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_WORD_OR_SYM_RE = re.compile(r"[A-Za-z0-9_]+|[^\s\w]")
_PROTECTED_KEYS = frozenset(
    {
        "status",
        "evidence_refs",
        "product_id",
        "order_id",
        "draft_id",
        "request_id",
        "price",
        "price_minor",
        "paid_amount_minor",
        "refund_amount_minor",
        "unit_price_minor",
        "currency",
        "catalog_task",
        "search_conditions",
        "resolved_period",
        "state",
        "eligible",
    }
)


def estimate_tokens(text: str) -> int:
    """Estimate LLM tokens accurately across English and CJK without external tokenizer downloads."""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    non_cjk = _CJK_RE.sub(" ", text)
    ascii_chars = sum(len(m) for m in _WORD_OR_SYM_RE.findall(non_cjk))
    return max(1, int(math.ceil(cjk_count * 1.35 + ascii_chars / 3.8)))


def estimate_message_tokens(message: Mapping[str, Any]) -> int:
    """Estimate tokens for one chat message dict including tool metadata."""
    total = 4
    content = message.get("content")
    if isinstance(content, str):
        total += estimate_tokens(content)
    elif content is not None:
        total += estimate_tokens(json.dumps(content, ensure_ascii=False, separators=(",", ":")))
    if message.get("name"):
        total += estimate_tokens(str(message["name"]))
    if message.get("tool_calls"):
        total += estimate_tokens(json.dumps(message["tool_calls"], ensure_ascii=False, separators=(",", ":")))
    return total


def estimate_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


@dataclass(frozen=True)
class ContextBudget:
    """Four-segment token budget separating static prefix from dynamic session & tool payloads."""

    max_total_tokens: int = 12_000
    max_system_tokens: int = 3_200
    max_memory_tokens: int = 1_600
    max_history_tokens: int = 4_200
    max_tool_tokens: int = 3_000


def _compress_text(text: str, max_tokens: int, query_terms: Sequence[str] = ()) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+|\n+", text) if s.strip()]
    if len(sentences) > 1 and query_terms:
        terms_low = [t.lower() for t in query_terms if t]
        scored = sorted(
            enumerate(sentences),
            key=lambda item: (-sum(1 for t in terms_low if t in item[1].lower()), item[0]),
        )
        picked: list[tuple[int, str]] = []
        used = 0
        for idx, sent in scored:
            st = estimate_tokens(sent)
            if used + st > max_tokens and picked:
                continue
            picked.append((idx, sent))
            used += st
            if used >= max_tokens:
                break
        if picked:
            picked.sort(key=lambda item: item[0])
            out = " ".join(s for _, s in picked)
            if estimate_tokens(out) <= max_tokens:
                return out
    # Fallback proportional character cap
    char_cap = max(80, int(max_tokens * 3.0))
    return text[:char_cap].rstrip() + "..."


def _trim_item(item: Any, per_field_tokens: int, query_terms: Sequence[str]) -> Any:
    if isinstance(item, str):
        return _compress_text(item, per_field_tokens, query_terms)
    if not isinstance(item, Mapping):
        return item
    out: dict[str, Any] = {}
    for k, v in item.items():
        if k in _PROTECTED_KEYS:
            out[k] = deepcopy(v)
        elif k in {"description", "text", "quote", "excerpt"} and isinstance(v, str):
            out[k] = _compress_text(v, per_field_tokens, query_terms)
        elif k in {"features", "attributes", "bullet_points"} and isinstance(v, list):
            kept: list[Any] = []
            for elem in v[:4]:
                if isinstance(elem, str):
                    kept.append(_compress_text(elem, max(32, per_field_tokens // 2), query_terms))
                else:
                    kept.append(elem)
            out[k] = kept
        elif isinstance(v, list) and len(v) > 8:
            out[k] = v[:8]
        else:
            out[k] = deepcopy(v)
    return out


def compress_tool_payload(
    payload: Mapping[str, Any],
    *,
    max_tokens: int = 3_000,
    query_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Shrink oversized tool outputs under token budget while preserving IDs, prices, and refs."""
    raw_dict = dict(payload)
    encoded = json.dumps(raw_dict, ensure_ascii=False, separators=(",", ":"))
    if estimate_tokens(encoded) <= max_tokens:
        return raw_dict

    out = deepcopy(raw_dict)
    data = out.get("data")
    if isinstance(data, list):
        item_budget = max(80, max_tokens // max(1, min(len(data), 8)))
        compressed_items = [_trim_item(item, item_budget, query_terms) for item in data]
        out["data"] = compressed_items
        while len(out["data"]) > 1 and estimate_tokens(json.dumps(out, ensure_ascii=False, separators=(",", ":"))) > max_tokens:
            out["data"].pop()
        if len(compressed_items) > len(out["data"]):
            out["omitted_items"] = len(compressed_items) - len(out["data"])
    elif isinstance(data, Mapping):
        out["data"] = _trim_item(data, max(120, max_tokens // 3), query_terms)
        if estimate_tokens(json.dumps(out, ensure_ascii=False, separators=(",", ":"))) > max_tokens:
            out["data"] = _trim_item(data, 64, query_terms)

    out["compressed"] = True
    return out


@dataclass(frozen=True)
class PackedContext:
    """Result of token-budgeted, prefix-cache-friendly prompt assembly."""

    static_system_policy: str
    static_prefix_sha256: str
    messages: list[dict[str, Any]]
    evidence_refs: frozenset[str]
    retained_turns: int
    omitted_turns: int
    evicted_turns: tuple[dict[str, Any], ...] = ()
    token_breakdown: dict[str, int] = field(default_factory=dict)


def _has_unresolved_write(turn: Mapping[str, Any]) -> bool:
    for msg in turn.get("messages", ()):
        if msg.get("role") == "tool":
            try:
                parsed = json.loads(msg.get("content") or "{}")
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict) and parsed.get("status") == "write_outcome_unknown":
                return True
    return False


def pack_context_prefix_friendly(
    static_policy: str,
    history: Sequence[Mapping[str, Any]],
    current_messages: Sequence[Mapping[str, Any]],
    *,
    dynamic_context_blocks: Sequence[Mapping[str, Any]] = (),
    budget: ContextBudget | None = None,
    recent_window: int = 4,
) -> PackedContext:
    """Assemble prompt keeping system prefix static and dynamic state at the tail before current turn."""
    cfg = budget or ContextBudget()
    prefix_sha = sha256(static_policy.encode("utf-8")).hexdigest()
    sys_tokens = estimate_tokens(static_policy)

    n = len(history)
    # Never drop turns with uncertain write outcomes; otherwise aim for last `recent_window` turns.
    first_unresolved = next((i for i, t in enumerate(history) if _has_unresolved_write(t)), n)
    default_start = max(0, n - max(0, recent_window))
    start_floor = min(first_unresolved, default_start) if first_unresolved < n else default_start

    dyn_blocks = [dict(b) for b in dynamic_context_blocks]
    cur_msgs = [dict(m) for m in current_messages]
    dyn_tokens = estimate_messages_tokens(dyn_blocks)
    cur_tokens = estimate_messages_tokens(cur_msgs)

    # First admit dynamic memory blocks within max_memory_tokens (drop lowest-priority tail blocks if oversized)
    while dyn_blocks and dyn_tokens > cfg.max_memory_tokens and len(dyn_blocks) > 1:
        dyn_blocks.pop()
        dyn_tokens = estimate_messages_tokens(dyn_blocks)

    chosen_start = n
    chosen_msgs: list[dict[str, Any]] = []
    chosen_refs: set[str] = set()
    hist_budget = min(cfg.max_history_tokens, max(0, cfg.max_total_tokens - sys_tokens - dyn_tokens - cur_tokens))

    # Greedily select longest suffix starting >= start_floor (or forced first_unresolved) fitting hist_budget
    limit_floor = min(first_unresolved, start_floor) if first_unresolved < n else start_floor
    for omitted in range(limit_floor, n + 1):
        candidate_turns = history[omitted:]
        msgs = [deepcopy(m) for t in candidate_turns for m in t.get("messages", ())]
        if estimate_messages_tokens(msgs) <= hist_budget or (first_unresolved < n and omitted == first_unresolved):
            chosen_start = omitted
            chosen_msgs = msgs
            chosen_refs = {str(r) for t in candidate_turns for r in (t.get("refs") or ())}
            break
    else:
        chosen_start = n
        chosen_msgs = []
        chosen_refs = set()

    assembled = [*chosen_msgs, *dyn_blocks, *cur_msgs]
    hist_tokens = estimate_messages_tokens(chosen_msgs)
    total_tokens = sys_tokens + hist_tokens + dyn_tokens + cur_tokens

    return PackedContext(
        static_system_policy=static_policy,
        static_prefix_sha256=prefix_sha,
        messages=assembled,
        evidence_refs=frozenset(chosen_refs),
        retained_turns=n - chosen_start,
        omitted_turns=chosen_start,
        evicted_turns=tuple(deepcopy(dict(t)) for t in history[:chosen_start]),
        token_breakdown={
            "system_tokens": sys_tokens,
            "history_tokens": hist_tokens,
            "memory_dynamic_tokens": dyn_tokens,
            "current_turn_tokens": cur_tokens,
            "total_tokens": total_tokens,
        },
    )
