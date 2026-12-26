"""Hybrid multi-prototype semantic intent router & state-guarded dynamic tool selector."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
import re
from time import perf_counter
from typing import Any, Iterable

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

# Bilingual capability prototypes covering both explicit tool intents and colloquial/symptom phrasing.
_GROUP_PROTOTYPES: dict[str, tuple[str, ...]] = {
    "catalog": (
        "find recommend search product item under budget dollars best cheapest alternative options",
        "compare two products side by side specifications dimensions weight material features rating reviews",
        "does this accessory case charger adapter cable fit compatible with my laptop phone tablet camera lens",
        "need something quiet lightweight durable ergonomic for dorm desk office kitchen outdoor gift",
        "allergic to wool latex silicone looking for breathable cotton stainless steel BPA free option",
        "幫我推荐找一款合适的商品 预算多少美元以内 性价比高 替代款式",
        "对比这两款产品的参数规格 尺寸重量 材质 评分和优缺点 哪个更值得买",
        "这个保护壳充电器转接头镜头盖能不能适配兼容我的电脑平板手机",
        "想给家里老人小孩或者宿舍办公挑个安静轻便好用的东西 有什么好选择",
        "对羊毛乳胶过敏 不要亮面塑料材质 想挑个纯棉或者不锈钢耐用的款式",
        "check product listing title snapshot price stock availability compatibility requirements",
        "quiet cooler bag microphone dog chew toy lens cap thermostat baking pan electric kettle usb hub",
    ),
    "orders": (
        "check my recent orders purchase history what did i buy last month last year delivery status",
        "when was my package parcel box delivered shipped arrived tracking order details line items",
        "how much money did i spend total spending summary monthly cash flow net spend highest lowest order",
        "wallet damage billing breakdown across delivered purchases and past refunds per month",
        "look up order number invoice receipt paid amount items ordered on my account",
        "查一下我最近买过的订单记录 上个月去年买了什么东西 发货签收送到没有",
        "帮我汇总统计一下账号总花费 每个月净支出 账单明细 花了多少钱 最高最低哪一单",
        "上礼拜前几天寄过来的那个包裹箱子是哪一笔交易 帮我核对下购买时间和实付金额",
        "看看我历史下单记录里重复买过最多的商品和退过款的账单",
    ),
    "after_sales": (
        "start a return refund exchange replacement for an item i bought after sales eligibility window",
        "the package parcel box that arrived yesterday was crushed dented cracked broken defective damaged",
        "my kid snapped the latch strap stopped working wrong size wrong fit doesnt turn on missing parts",
        "draft submit confirm cancel after sales request claim return deadline exchange policy check",
        "received faulty leaking scratched product from last week delivery want my money back or swap",
        "我想申请退货换货退款 看看这笔订单还在不在售后退换期限内 能不能退",
        "上礼拜寄过来的包裹盒子瘪了 里头东西裂了坏了有瑕疵用不了 怎么处理",
        "买回来发现尺码不合适型号买错了扣子断了 想换一个新的或者退掉",
        "帮我创建生成售后草稿 我已经在页面确认同意了 请正式提交退换货或价保申请",
        "查看我已经提交的售后单进度和申请状态",
    ),
    "prices_stores": (
        "price history historical price fluctuations did the price drop cheaper now since i bought it",
        "claim price protection price match difference refund because current seller quote offer is lower",
        "what new arrivals fresh drops new listings came out at the stores brands i follow recently",
        "check store activity latest releases from official store shop this week",
        "查一下这款商品的历史价格走势 比我买的时候降价便宜了吗 能不能申请价保退差价",
        "我关注的店铺和牌子最近几天有没有上新什么新款好货 最新上架列表",
        "看看这家官方旗舰店最近一周或一个月上了哪些新品",
    ),
    "knowledge": (
        "official buying guide selection principles maintenance care safety standard rule policy",
        "how to cancel skip pause subscription box magazine renewal billing cutoff days before charge",
        "difference between bevel up vs bevel down hand plane sharpening angle nutrition fda label rules",
        "irrigation fittings skincare ingredients digital music software license redemption instructions",
        "do you have an official guide on warranty transfer customs duty cross border policy",
        "选购指南 挑选原则 保养维护安全标准 平台官方规则说明",
        "订阅礼盒或杂志怎么取消跳过暂停 扣费续费前几天操作生效",
        "这两种工艺材质有什么区别 怎么看营养成分表或官方使用指南",
        "知识库里有没有关于跨境关税延保转移或礼品卡使用范围的说明",
    ),
    "ambiguous_chitchat": (
        "can you help me out quickly i have a quick question need a favor",
        "are you there testing something wait a second let me check",
        "有个事想问下 帮个忙 在吗 稍等一下",
    ),
}

_ASIN_OR_URL_RE = re.compile(r"\bB0[A-Z0-9]{8}\b|amazon\.com/(?:dp|gp/product)/[a-z0-9]{10}", re.I)
_ORDER_ID_RE = re.compile(r"\b(?:MOCK-[A-Z0-9-]+-ORD-\d+|ORD-[A-Z0-9]{3,})\b", re.I)
_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

# High-precision structural lexical cues retained as fast deterministic anchors alongside semantic scoring.
_CATALOG_ANCHOR_RE = re.compile(
    r"\b(?:recommend|search|find|compare|comparison|compatible|compatibility|under\s*\$\d+|below\s*\$\d+|specs?|dimensions?)\b|"
    r"推荐|找一款|对比|比较|规格|参数|兼容|适配",
    re.I,
)
_ORDERS_ANCHOR_RE = re.compile(
    r"\b(?:orders?|ordered|purchased|delivered|spending|cash\s*flow)\b|订单|买过|总花费|净支出|现金流",
    re.I,
)
_AFTER_SALES_ANCHOR_RE = re.compile(
    r"\b(?:return|exchange|replacement|price\s*protection|refund|after[-\s]*sales|crushed|cracked|defective|damaged)\b|"
    r"退货|换货|售后|价保|价格保护|退款|瘪了|裂了|坏了|瑕疵",
    re.I,
)
_PRICES_STORES_ANCHOR_RE = re.compile(
    r"\b(?:price\s*history|historical\s*price|price\s*drop|price\s*protection|price\s*match|arrivals?|followed\s*stores?)\b|"
    r"历史价格|降价|价保|店铺上新|关注店铺|上了什么新款|新款好货",
    re.I,
)
_KNOWLEDGE_ANCHOR_RE = re.compile(
    r"\b(?:buying\s*guide|official\s*guide|buying\s*principle|cancel\s+subscription|skip\s+renewal|hand\s*plane)\b|"
    r"选购指南|官方指南|挑选原则|取消订阅|跳过续费",
    re.I,
)
_PRICE_CLAIM_COUPLE_RE = re.compile(
    r"\b(?:cheaper|price\s*protection|price\s*match|price\s*drop|money\s*back|bought|purchased|paid|offer)\b|"
    r"价保|保价|降价|退差价|买的时候|便宜了",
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
_GENERIC_HELP_RE = re.compile(
    r"^\s*(?:can you help(?: me(?: out)?)?(?: quickly| real quick)?|help me(?: out)?|i need help|quick question|"
    r"能帮我一下吗|帮个忙|有个问题想问)[?!.\s]*$",
    re.I,
)


def _extract_features(text: str) -> Counter[str]:
    """Extract bilingual word unigrams/bigrams, ASCII char 3/4-grams, and CJK char 1/2/3-grams."""
    low = (text or "").lower()
    feats: Counter[str] = Counter()

    words = _ASCII_WORD_RE.findall(low)
    for w in words:
        if len(w) >= 2:
            feats[f"w:{w}"] += 1.5
        padded = f"#{w}#"
        if len(padded) >= 4:
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        feats[f"c:{padded[i : i + n]}"] += 0.45
    for i in range(len(words) - 1):
        if len(words[i]) >= 2 and len(words[i + 1]) >= 2:
            feats[f"bg:{words[i]}_{words[i + 1]}"] += 1.6

    for run in _CJK_RUN_RE.findall(low):
        for ch in run:
            feats[f"zh1:{ch}"] += 0.55
        for n, weight in ((2, 1.65), (3, 1.85)):
            if len(run) >= n:
                for i in range(len(run) - n + 1):
                    feats[f"zh{n}:{run[i : i + n]}"] += weight
    return feats


class SemanticCapabilityIndex:
    """Zero-network bilingual char/word n-gram TF-IDF multi-prototype intent classifier (<1 ms)."""

    def __init__(self, prototypes: dict[str, tuple[str, ...]]):
        docs: list[tuple[str, Counter[str]]] = []
        df: Counter[str] = Counter()
        for group, texts in prototypes.items():
            for txt in texts:
                tf = _extract_features(txt)
                if tf:
                    docs.append((group, tf))
                    for feat in tf:
                        df[feat] += 1

        total_docs = max(1, len(docs))
        self.idf: dict[str, float] = {
            feat: math.log((1.0 + total_docs) / (1.0 + freq)) + 1.0
            for feat, freq in df.items()
        }
        self.group_vectors: dict[str, list[dict[str, float]]] = {g: [] for g in prototypes}
        for group, tf in docs:
            vec = self._to_unit_tfidf(tf)
            if vec:
                self.group_vectors[group].append(vec)

    def _to_unit_tfidf(self, tf: Counter[str]) -> dict[str, float]:
        raw: dict[str, float] = {}
        norm_sq = 0.0
        for feat, count in tf.items():
            idf = self.idf.get(feat)
            if idf is None:
                continue
            val = (1.0 + math.log(count)) * idf
            raw[feat] = val
            norm_sq += val * val
        if norm_sq <= 1e-12:
            return {}
        inv = 1.0 / math.sqrt(norm_sq)
        return {feat: val * inv for feat, val in raw.items()}

    def score_groups(self, text: str) -> dict[str, float]:
        q_vec = self._to_unit_tfidf(_extract_features(text))
        if not q_vec:
            return {g: 0.0 for g in self.group_vectors}
        scores: dict[str, float] = {}
        for group, protos in self.group_vectors.items():
            sims: list[float] = []
            for p_vec in protos:
                # Iterate smaller dict for fast sparse dot product
                if len(q_vec) <= len(p_vec):
                    dot = sum(v * p_vec.get(k, 0.0) for k, v in q_vec.items())
                else:
                    dot = sum(v * q_vec.get(k, 0.0) for k, v in p_vec.items())
                sims.append(dot)
            if not sims:
                scores[group] = 0.0
            else:
                sims.sort(reverse=True)
                top_k = sims[: min(3, len(sims))]
                scores[group] = 0.68 * sims[0] + 0.32 * (sum(top_k) / len(top_k))
        return scores


@lru_cache(maxsize=1)
def _semantic_index() -> SemanticCapabilityIndex:
    return SemanticCapabilityIndex(_GROUP_PROTOTYPES)


def route_tools_regex_legacy(
    message: str,
    authorized_tools: dict[str, dict],
    *,
    history: Iterable[dict] = (),
    pending_writes: int = 0,
    waiting_drafts: int = 0,
    min_confidence: float = 0.6,
) -> RouteDecision:
    """Legacy keyword-only router retained strictly for A/B benchmark comparisons."""
    started = perf_counter()
    total_authorized = len(authorized_tools)
    text = message.strip()
    matched: list[str] = []
    conf = 0.0
    if _ASIN_OR_URL_RE.search(text) or _CATALOG_ANCHOR_RE.search(text):
        matched.append("catalog")
        conf = max(conf, 0.85)
    if _ORDERS_ANCHOR_RE.search(text):
        matched.append("orders")
        conf = max(conf, 0.88)
    if re.search(r"\b(?:return|exchange|replacement|price\s*protection|refund|after[-\s]*sales)\b|退货|换货|售后|价保|退款", text, re.I) or pending_writes > 0 or waiting_drafts > 0:
        for g in ("after_sales", "orders"):
            if g not in matched:
                matched.append(g)
        conf = max(conf, 0.90)
    if _PRICES_STORES_ANCHOR_RE.search(text):
        if "prices_stores" not in matched:
            matched.append("prices_stores")
        conf = max(conf, 0.84)
    if _KNOWLEDGE_ANCHOR_RE.search(text):
        if "knowledge" not in matched:
            matched.append("knowledge")
        conf = max(conf, 0.82)
    if not matched or conf < min_confidence:
        return RouteDecision(
            groups=tuple(sorted(CAPABILITY_GROUPS)),
            selected_tools=dict(authorized_tools),
            confidence=conf,
            fallback_to_all=True,
            reason="legacy_low_confidence_fallback",
            route_ms=round((perf_counter() - started) * 1000.0, 3),
            pruned_count=0,
            total_authorized=total_authorized,
        )
    allowed = {t for g in matched for t in CAPABILITY_GROUPS.get(g, ())}
    selected = {k: v for k, v in authorized_tools.items() if k in allowed}
    if not selected:
        return RouteDecision(
            groups=tuple(sorted(CAPABILITY_GROUPS)),
            selected_tools=dict(authorized_tools),
            confidence=conf,
            fallback_to_all=True,
            reason="legacy_empty_fallback",
            route_ms=round((perf_counter() - started) * 1000.0, 3),
            pruned_count=0,
            total_authorized=total_authorized,
        )
    return RouteDecision(
        groups=tuple(matched),
        selected_tools=selected,
        confidence=conf,
        fallback_to_all=False,
        reason="legacy_regex",
        route_ms=round((perf_counter() - started) * 1000.0, 3),
        pruned_count=total_authorized - len(selected),
        total_authorized=total_authorized,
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
                if _ASIN_OR_URL_RE.search(u) or _CATALOG_ANCHOR_RE.search(u):
                    groups.add("catalog")
                if _ORDERS_ID_OR_CUE(u):
                    groups.add("orders")
                if _AFTER_SALES_ANCHOR_RE.search(u):
                    groups.update(("after_sales", "orders"))
                if _PRICES_STORES_ANCHOR_RE.search(u):
                    groups.add("prices_stores")
                if _KNOWLEDGE_ANCHOR_RE.search(u):
                    groups.add("knowledge")
    return groups


def _ORDERS_ID_OR_CUE(text: str) -> bool:
    return bool(_ORDER_ID_RE.search(text) or _ORDERS_ANCHOR_RE.search(text))


def route_tools(
    message: str,
    authorized_tools: dict[str, dict],
    *,
    history: Iterable[dict] = (),
    pending_writes: int = 0,
    waiting_drafts: int = 0,
    min_confidence: float = 0.6,
    semantic_reranker: Any = None,
) -> RouteDecision:
    """Select minimal authorized tool subset via hybrid semantic prototype similarity + hard state invariants."""
    started = perf_counter()
    total_authorized = len(authorized_tools)
    text = (message or "").strip()

    if not text or _GENERIC_HELP_RE.match(text):
        elapsed_ms = round((perf_counter() - started) * 1000.0, 3)
        return RouteDecision(
            groups=tuple(sorted(CAPABILITY_GROUPS)),
            selected_tools=dict(authorized_tools),
            confidence=0.25,
            fallback_to_all=True,
            reason="low_confidence_fallback",
            route_ms=elapsed_ms,
            pruned_count=0,
            total_authorized=total_authorized,
        )

    if _SMALLTALK_RE.match(text) and pending_writes == 0 and waiting_drafts == 0:
        prev = _history_groups(history)
        if not prev:
            selected = {k: v for k, v in authorized_tools.items() if k in CAPABILITY_GROUPS["knowledge"]}
            if selected:
                return RouteDecision(
                    groups=("knowledge",),
                    selected_tools=selected,
                    confidence=0.75,
                    fallback_to_all=False,
                    reason="greeting",
                    route_ms=round((perf_counter() - started) * 1000.0, 3),
                    pruned_count=total_authorized - len(selected),
                    total_authorized=total_authorized,
                )

    raw_scores = _semantic_index().score_groups(text)
    chitchat_score = raw_scores.get("ambiguous_chitchat", 0.0)
    domain_scores: dict[str, float] = {g: raw_scores.get(g, 0.0) for g in CAPABILITY_GROUPS}
    signals: list[str] = []

    # 1. Hard structural & state invariants
    has_asin = bool(_ASIN_OR_URL_RE.search(text))
    if has_asin:
        domain_scores["catalog"] = max(domain_scores["catalog"], 0.55)
        signals.append("asin_or_url")
    if _ORDER_ID_RE.search(text):
        domain_scores["orders"] = max(domain_scores["orders"], 0.55)
        signals.append("order_id")
    if pending_writes > 0 or waiting_drafts > 0:
        domain_scores["after_sales"] = max(domain_scores["after_sales"], 0.58)
        domain_scores["orders"] = max(domain_scores["orders"], 0.52)
        signals.append("pending_after_sales_state")

    # 2. High-precision anchor boosts blended smoothly with n-gram TF-IDF prototype scores
    if _CATALOG_ANCHOR_RE.search(text):
        domain_scores["catalog"] += 0.14
        signals.append("catalog_anchor")
    if _ORDERS_ANCHOR_RE.search(text):
        domain_scores["orders"] += 0.15
        signals.append("orders_anchor")
    if _AFTER_SALES_ANCHOR_RE.search(text):
        domain_scores["after_sales"] += 0.16
        signals.append("after_sales_anchor")
    if _PRICES_STORES_ANCHOR_RE.search(text):
        domain_scores["prices_stores"] += 0.16
        signals.append("prices_stores_anchor")
    if _KNOWLEDGE_ANCHOR_RE.search(text):
        domain_scores["knowledge"] += 0.16
        signals.append("knowledge_anchor")

    # Optional ONNX cross-encoder semantic tie-breaker on borderline queries when caller supplies a loaded reranker
    if semantic_reranker is not None and max(domain_scores.values(), default=0.0) < 0.24:
        proto_docs = [(g, " ; ".join(_GROUP_PROTOTYPES[g][:3])) for g in CAPABILITY_GROUPS]
        try:
            reranked = semantic_reranker.rerank(text, proto_docs, top_k=2)
            if reranked and reranked[0][1] > 0.0:
                domain_scores[reranked[0][0]] += 0.12
                signals.append("onnx_semantic_boost")
        except Exception:
            pass

    ranked = sorted(domain_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top_group, top_score = ranked[0]

    # Map calibrated semantic + anchor score into [0, 1] confidence
    # Empirically: random/vague queries score < 0.13; genuine colloquial domain queries score >= 0.155
    if chitchat_score > top_score + 0.02 and not signals:
        calibrated_conf = 0.35
    elif top_score < 0.145:
        calibrated_conf = round(min(0.55, top_score * 3.5), 3)
    else:
        calibrated_conf = round(min(0.97, 0.62 + (top_score - 0.145) * 1.15), 3)

    matched_groups: list[str] = []
    if calibrated_conf >= min_confidence:
        matched_groups.append(top_group)
        signals.append(f"sem:{top_group}")
        # Multi-intent co-selection for secondary groups with strong absolute or relative score
        for grp, sc in ranked[1:]:
            if sc >= 0.20 or (top_score > 0 and sc >= max(0.15, top_score * 0.80)):
                matched_groups.append(grp)
                signals.append(f"sem_co:{grp}")

    # 3. Domain coupling invariants (after-sales & price-match require order lookup tools)
    if "after_sales" in matched_groups and "orders" not in matched_groups:
        matched_groups.append("orders")
    if "prices_stores" in matched_groups:
        if has_asin and "catalog" not in matched_groups:
            matched_groups.append("catalog")
        if _PRICE_CLAIM_COUPLE_RE.search(text):
            for grp in ("orders", "after_sales"):
                if grp not in matched_groups:
                    matched_groups.append(grp)

    # 4. Conversational history carryover for short / anaphoric follow-ups
    prev_groups = _history_groups(history)
    if prev_groups and (_FOLLOWUP_RE.search(text) or len(text.split()) <= 10 or not matched_groups):
        for grp in sorted(prev_groups):
            if grp not in matched_groups:
                matched_groups.append(grp)
        signals.append("history_carryover")
        calibrated_conf = max(calibrated_conf, 0.78)

    if not matched_groups or calibrated_conf < min_confidence:
        elapsed_ms = round((perf_counter() - started) * 1000.0, 3)
        return RouteDecision(
            groups=tuple(sorted(CAPABILITY_GROUPS)),
            selected_tools=dict(authorized_tools),
            confidence=calibrated_conf,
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
        elapsed_ms = round((perf_counter() - started) * 1000.0, 3)
        return RouteDecision(
            groups=tuple(sorted(CAPABILITY_GROUPS)),
            selected_tools=dict(authorized_tools),
            confidence=calibrated_conf,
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
        confidence=calibrated_conf,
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
