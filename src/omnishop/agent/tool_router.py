"""Lightweight bilingual intent router & dynamic tool subset selector."""

from __future__ import annotations

from dataclasses import dataclass
import re
from time import perf_counter
from typing import Iterable

from omnishop.agent.model import (
    AFTER_SALES_GUIDANCE,
    BASE_POLICY,
    FOLLOWS_GUIDANCE,
    ORDER_GUIDANCE,
    PRICE_AND_STORE_GUIDANCE,
    WRITE_RECOVERY_GUIDANCE,
)

CAPABILITY_GROUPS: dict[str, tuple[str, ...]] = {
    "catalog": (
        "search_catalog",
        "get_products",
        "get_product_evidence",
        "verify_product_requirements",
        "read_product_field",
    ),
    "orders": (
        "search_orders",
        "get_order_details",
        "analyze_orders",
    ),
    "after_sales": (
        "check_after_sales",
        "draft_after_sales",
        "submit_after_sales",
        "list_after_sales_requests",
        "get_after_sales_request",
    ),
    "prices_stores": (
        "get_price_history",
        "list_store_arrivals",
        "list_followed_store_arrivals",
    ),
    "knowledge": (
        "search_buying_knowledge",
    ),
}

_TOOL_TO_GROUP = {
    tool_name: group
    for group, names in CAPABILITY_GROUPS.items()
    for tool_name in names
}

_ASIN_OR_URL_RE = re.compile(r"\bB0[A-Z0-9]{8}\b|amazon\.com/(?:dp|gp/product)/[a-z0-9]{10}", re.I)
_CATALOG_RE = re.compile(
    r"\b(?:recommend|looking for|search|find|compare|comparison|fit|compatible|compatibility|budget|under|below|"
    r"at most|cheapest|best|alternative|options|specs?|specifications?|features?|dimensions?|details?|product|item|"
    r"harness|cooler|microphone|case|thermostat|adapter|cup|plane|tablet|magazine|subscription|box)\b|"
    r"推荐|找一款|对比|比较|规格|参数|兼容|适配|预算|商品|详情|尺寸",
    re.I,
)
_ORDERS_RE = re.compile(
    r"\b(?:orders?|ordered|bought|purchased|purchase|delivered|delivery|arrived|shipped|spent|spend|spending|"
    r"cash\s*flow|refund(?:ed)?|extrema|highest|lowest|earliest|latest|summary|average|month|last year|recent)\b|"
    r"订单|买过|购买|消费|支出|花了|现金流|收货|签收|送到|发货|下单",
    re.I,
)
_AFTER_SALES_RE = re.compile(
    r"\b(?:return|exchange|replace|replacement|price\s*protection|price\s*drop|money back|refund|"
    r"after[-\s]*sales|draft|confirm(?:ed)?|submit|eligibility|eligible|request)\b|"
    r"退货|换货|售后|价保|价格保护|保价|草稿|确认|提交|退款",
    re.I,
)
_PRICES_STORES_RE = re.compile(
    r"\b(?:price\s*history|historical\s*price|cheaper|price\s*drop|price\s*protection|quote|offer|seller|variant|"
    r"edition|store|arrivals?|new\s*listings?|followed\s*stores?|following)\b|"
    r"历史价格|降价|报价|店铺|上新|关注店铺",
    re.I,
)
_KNOWLEDGE_RE = re.compile(
    r"\b(?:guide|buying\s*principle|standard|rule|policy|cancel|skip|bill(?:ing)?|renew|subscription|"
    r"how\s+(?:do|to|does)|what\s+is|difference\s+between|should\s+i|recommend(?:ed)?\s+way|hand\s*plane|bevel|"
    r"sharpness|safety|maintenance|care|fda|nutrition|servings?|labels?)\b|"
    r"选购指南|原则|标准|政策|规则|订阅|取消|跳过|扣费|续费|怎么选|区别",
    re.I,
)
_FOLLOWUP_RE = re.compile(
    r"\b(?:it|that|this|those|them|one|same|looks?\s*fine|send\s*it|submit|confirmed|instead|also|what\s+about|"
    r"under\s*\$?\d+|below\s*\$?\d+)\b|这个|那个|它|刚才|同意|确认|提交|换成|那",
    re.I,
)
_SMALLTALK_RE = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank you|ok|okay|good morning|你好|谢谢|收到)[!.\s]*$",
    re.I,
)


@dataclass(frozen=True)
class RouteDecision:
    groups: tuple[str, ...]
    selected_tools: dict[str, dict]
    confidence: float
    fallback_to_all: bool
    reason: str
    route_ms: float
    pruned_count: int
    total_authorized: int


def _history_groups(history: Iterable[dict]) -> set[str]:
    groups: set[str] = set()
    for turn in history:
        for msg in turn.get("messages", ()):
            if msg.get("role") == "tool" and msg.get("name") in _TOOL_TO_GROUP:
                groups.add(_TOOL_TO_GROUP[msg["name"]])
            elif msg.get("role") == "user" and isinstance(msg.get("content"), str):
                u = msg["content"]
                if _ASIN_OR_URL_RE.search(u) or _CATALOG_RE.search(u):
                    groups.add("catalog")
                if _ORDERS_RE.search(u):
                    groups.add("orders")
                if _AFTER_SALES_RE.search(u):
                    groups.update(("after_sales", "orders"))
                if _PRICES_STORES_RE.search(u):
                    groups.add("prices_stores")
                if _KNOWLEDGE_RE.search(u):
                    groups.add("knowledge")
    return groups


def route_tools(
    message: str,
    authorized_tools: dict[str, dict],
    *,
    history: Iterable[dict] = (),
    pending_writes: int = 0,
    waiting_drafts: int = 0,
    min_confidence: float = 0.6,
) -> RouteDecision:
    """Select the minimal authorized tool subset for the user query, with confidence fallback."""
    started = perf_counter()
    total_authorized = len(authorized_tools)
    text = message.strip()

    matched_groups: list[str] = []
    signals: list[str] = []
    confidence = 0.0

    has_asin = bool(_ASIN_OR_URL_RE.search(text))
    if has_asin:
        matched_groups.append("catalog")
        signals.append("asin_or_url")
        confidence = max(confidence, 0.92)

    if _CATALOG_RE.search(text):
        if "catalog" not in matched_groups:
            matched_groups.append("catalog")
        signals.append("catalog_cue")
        confidence = max(confidence, 0.85)

    if _ORDERS_RE.search(text):
        matched_groups.append("orders")
        signals.append("orders_cue")
        confidence = max(confidence, 0.88)

    if _AFTER_SALES_RE.search(text) or pending_writes > 0 or waiting_drafts > 0:
        if "after_sales" not in matched_groups:
            matched_groups.append("after_sales")
        if "orders" not in matched_groups:
            matched_groups.append("orders")
        signals.append("after_sales_or_pending_state")
        confidence = max(confidence, 0.90)

    if _PRICES_STORES_RE.search(text):
        if "prices_stores" not in matched_groups:
            matched_groups.append("prices_stores")
        if has_asin and "catalog" not in matched_groups:
            matched_groups.append("catalog")
        # Price protection / "cheaper now on the one I bought" also relies on after_sales & orders.
        if re.search(r"cheaper|price\s*protection|money\s*back|bought|offer|价保|降价", text, re.I):
            for grp in ("orders", "after_sales"):
                if grp not in matched_groups:
                    matched_groups.append(grp)
        signals.append("prices_stores_cue")
        confidence = max(confidence, 0.84)

    if _KNOWLEDGE_RE.search(text):
        if "knowledge" not in matched_groups:
            matched_groups.append("knowledge")
        signals.append("knowledge_cue")
        confidence = max(confidence, 0.82)

    if _SMALLTALK_RE.match(text) and not matched_groups:
        # Conversational greeting: only keep lightweight lookup or fallback safely.
        matched_groups.append("knowledge")
        signals.append("greeting")
        confidence = 0.75

    # Carry over active domain groups for follow-up turns.
    prev_groups = _history_groups(history)
    if prev_groups and (_FOLLOWUP_RE.search(text) or len(text.split()) <= 10 or not matched_groups):
        for grp in sorted(prev_groups):
            if grp not in matched_groups:
                matched_groups.append(grp)
        signals.append("history_carryover")
        confidence = max(confidence, 0.78)

    # Disallow routing below confidence or when no signal fired -> fallback to all authorized tools.
    if not matched_groups or confidence < min_confidence:
        elapsed_ms = round((perf_counter() - started) * 1000.0, 3)
        return RouteDecision(
            groups=tuple(sorted(CAPABILITY_GROUPS)),
            selected_tools=dict(authorized_tools),
            confidence=confidence,
            fallback_to_all=True,
            reason="low_confidence_fallback",
            route_ms=elapsed_ms,
            pruned_count=0,
            total_authorized=total_authorized,
        )

    allowed_names = {
        tool_name
        for grp in matched_groups
        for tool_name in CAPABILITY_GROUPS.get(grp, ())
    }
    selected = {
        name: spec
        for name, spec in authorized_tools.items()
        if name in allowed_names
    }
    if not selected:
        # Never end up with an empty tool dictionary when authorized tools exist and request isn't pure chat.
        elapsed_ms = round((perf_counter() - started) * 1000.0, 3)
        return RouteDecision(
            groups=tuple(sorted(CAPABILITY_GROUPS)),
            selected_tools=dict(authorized_tools),
            confidence=confidence,
            fallback_to_all=True,
            reason="empty_intersection_fallback",
            route_ms=elapsed_ms,
            pruned_count=0,
            total_authorized=total_authorized,
        )

    elapsed_ms = round((perf_counter() - started) * 1000.0, 3)
    return RouteDecision(
        groups=tuple(matched_groups),
        selected_tools=selected,
        confidence=confidence,
        fallback_to_all=False,
        reason="+".join(signals),
        route_ms=elapsed_ms,
        pruned_count=total_authorized - len(selected),
        total_authorized=total_authorized,
    )


def compact_policy_for_tools(tools: dict[str, dict]) -> str:
    """Compose minimal system policy retaining only guidance sections relevant to active tools."""
    head, sep, catalog_section = BASE_POLICY.partition("\nCatalog and guides\n")
    parts = [head]
    has_catalog_or_knowledge = any(
        name in tools for name in (*CAPABILITY_GROUPS["catalog"], *CAPABILITY_GROUPS["knowledge"])
    )
    if has_catalog_or_knowledge and sep:
        parts.append(sep + catalog_section)
    if any(name in tools for name in ("search_orders", "get_order_details", "analyze_orders")):
        parts.append(ORDER_GUIDANCE)
    if any(name in tools for name in ("get_price_history", "list_store_arrivals", "list_followed_store_arrivals")):
        parts.append(PRICE_AND_STORE_GUIDANCE)
    if "list_followed_store_arrivals" in tools:
        parts.append(FOLLOWS_GUIDANCE)
    if any(name in tools for name in CAPABILITY_GROUPS["after_sales"]):
        parts.append(AFTER_SALES_GUIDANCE)
        parts.append(WRITE_RECOVERY_GUIDANCE)
    return "".join(parts)
