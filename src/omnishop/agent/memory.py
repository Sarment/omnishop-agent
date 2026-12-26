"""Three-tier agent memory: rolling summary, episodic card recall, and cross-session user profile."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable, Sequence
from uuid import uuid4

from omnishop.runtime.context_manager import estimate_tokens
from omnishop.runtime.step_store import owner_hash

_ORDER_TOOLS = frozenset(
    {
        "search_orders",
        "get_order_details",
        "analyze_orders",
        "check_after_sales",
        "draft_after_sales",
        "submit_after_sales",
        "list_after_sales_requests",
        "get_after_sales_request",
    }
)
_FOLLOW_TOOLS = frozenset({"list_followed_store_arrivals"})
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+", re.I)

_DEVICE_PATTERNS = (
    re.compile(r"\b(MacBook\s+(?:Air|Pro)\s+[A-Z0-9]{4,6})\b", re.I),
    re.compile(r"\b(iPad\s+(?:Air|Pro|Mini)?\s*[0-9A-Z]*)\b", re.I),
    re.compile(r"\b(iPhone\s+\d+(?:\s+(?:Pro|Max|Plus|Mini))*)\b", re.I),
    re.compile(r"\b(Sony\s+WH-[A-Z0-9-]+)\b", re.I),
    re.compile(r"\b(A\d{4})\b"),
)
_BUDGET_RE = re.compile(
    r"(?:\b(?:under|below|max(?:imum)?|at most|less than|budget(?:\s+of|\s+is)?)\s*\$?\s*(\d+(?:\.\d{1,2})?)\b"
    r"|(?:预算|不超过|低于|以内)\s*(?:\$|¥|￥)?\s*(\d+(?:\.\d{1,2})?)\s*(?:美元|刀|块|元|usd)?)",
    re.I,
)
_AVOID_RE = re.compile(
    r"(?:\b(?:allergic\s+to|allergy\s+to|avoid|no\s+glossy|without\s+any|hate|never\s+recommend)\s+([a-z0-9][a-z0-9\s\-]{1,32})"
    r"|(?:对([\u4e00-\u9fffA-Za-z]{1,10})过敏|不要([\u4e00-\u9fffA-Za-z]{1,12}材质|亮面|反光|刺鼻)))",
    re.I,
)
_ORDER_ID_REDACT_RE = re.compile(r"\b(?:MOCK-[A-Z0-9-]+-ORD-\d+|ORD-[A-Z0-9-]+)\b", re.I)

_LLM_SUMMARY_SYSTEM_PROMPT = (
    "You maintain compact rolling shopping memory for an e-commerce assistant when older turns slide out of the active window.\n"
    "Exact IDs, prices, and order records are already stored separately in deterministic JSON slots — DO NOT repeat order IDs or billing totals.\n"
    "Extract and merge ONLY open-ended user context:\n"
    "1. soft_constraints: up to 6 concise strings capturing recipient traits, allergies/material taboos, usage environment (e.g. quiet dorm, arthritis-friendly), size/fit, style, or updated budget/spec rules. If a newer turn overrides an older preference, replace the outdated one.\n"
    "2. rejected_items: up to 4 concise strings noting products, brands, or styles the user explicitly ruled out and why.\n"
    "3. narrative_note: 1-2 short sentences (<= 45 words) summarizing the user's current overarching shopping goal.\n"
    "4. durable_preferences: up to 4 cross-session preferences strictly using namespace in "
    '["budget","device_model","size_fit","brand_preference","avoid_material","language"], '
    'each formatted as {"namespace":"...","mem_key":"...","value":"...","confidence":0.85}.\n'
    'Return strict JSON: {"soft_constraints":[...],"rejected_items":[...],"narrative_note":"...","durable_preferences":[...]}'
)

# Lightweight bilingual cross-reference cues so Chinese queries ("适配器", "电源", "平底锅") match English cards
_BILINGUAL_SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("适配器", ("adapter", "power", "charger", "5v")),
    ("电源", ("adapter", "power", "cord", "charger")),
    ("派盘", ("quiche", "pan", "baking")),
    ("烤盘", ("quiche", "pan", "baking")),
    ("窗帘", ("curtain", "blackout")),
    ("镜头盖", ("lens", "cap")),
    ("玩具", ("toy", "chew")),
    ("磨牙", ("teething", "chew")),
    ("便宜", ("cheaper", "price")),
    ("贵", ("expensive", "price")),
    ("那款", ("product",)),
    ("之前", ("earlier",)),
)


def _query_terms(text: str) -> set[str]:
    low = (text or "").lower()
    terms = {m.group(0) for m in _TOKEN_RE.finditer(low) if len(m.group(0)) >= 2 or _CJK_RE.match(m.group(0))}
    for zh, en_words in _BILINGUAL_SYNONYMS:
        if zh in text:
            terms.update(en_words)
    return terms


def _scope_for_tool(name: str, refs: Sequence[str]) -> str:
    if name in _ORDER_TOOLS or any(str(r).startswith(("order:", "orders:", "after_sales:")) for r in refs):
        return "owned_orders"
    if name in _FOLLOW_TOOLS or any(str(r).startswith("follows:") for r in refs):
        return "owned_follows"
    return "public"


@dataclass
class ConversationSummary:
    """Tier 1 rolling memory combining exact deterministic entity JSON slots with incremental LLM soft-constraint summary."""

    viewed_products: dict[str, dict[str, Any]] = field(default_factory=dict)
    viewed_orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    after_sales: dict[str, dict[str, Any]] = field(default_factory=dict)
    followed_stores: dict[str, Any] = field(default_factory=dict)
    active_constraints: list[str] = field(default_factory=list)
    soft_constraints: list[str] = field(default_factory=list)
    rejected_items: list[str] = field(default_factory=list)
    narrative_note: str = ""
    llm_summary_count: int = 0
    folded_turn_count: int = 0

    def fold_turn(self, turn: dict[str, Any], turn_index: int) -> None:
        self.folded_turn_count += 1
        for msg in turn.get("messages", ()):
            role = msg.get("role")
            if role == "user":
                content = str(msg.get("content") or "").strip()
                if content:
                    for m in _DEVICE_PATTERNS:
                        hit = m.search(content)
                        if hit:
                            note = f"device:{hit.group(1)}"
                            if note not in self.active_constraints:
                                self.active_constraints.append(note)
                    bm = _BUDGET_RE.search(content)
                    if bm:
                        amt = bm.group(1) or bm.group(2)
                        if amt:
                            note = f"budget_usd<= {amt}"
                            self.active_constraints = [c for c in self.active_constraints if not c.startswith("budget_usd<=")]
                            self.active_constraints.append(note)
                    for am in _AVOID_RE.finditer(content):
                        raw_avoid = next((g for g in am.groups() if g), "").strip(" ,.;:!?，。！？")
                        if raw_avoid:
                            cleaned = re.split(r"\b(?:and|or|because|since|for)\b", raw_avoid, maxsplit=1, flags=re.I)[0].strip()
                            if cleaned:
                                note = f"avoid:{cleaned[:36]}"
                                if note not in self.active_constraints:
                                    self.active_constraints.append(note)
                continue
            if role != "tool":
                continue
            tname = str(msg.get("name") or "")
            try:
                payload = json.loads(msg.get("content") or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict) or payload.get("status") not in {"ok", "ineligible"}:
                continue
            refs = [str(r) for r in (payload.get("evidence_refs") or ())]
            scope = _scope_for_tool(tname, refs)
            data = payload.get("data")

            if tname in {"search_catalog", "get_products"} and isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("product_id"):
                        pid = str(item["product_id"])
                        item_refs = [r for r in refs if pid in r] or refs[:3]
                        self.viewed_products[pid] = {
                            "product_id": pid,
                            "title": str(item.get("title") or "")[:90],
                            "price": item.get("price"),
                            "currency": item.get("currency", "USD"),
                            "domain": item.get("source_domain") or item.get("domain"),
                            "turn": turn_index,
                            "refs": item_refs,
                            "scope": "public",
                        }
            elif tname in {"search_orders", "get_order_details"}:
                rows = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
                for row in rows:
                    if isinstance(row, dict) and row.get("order_id"):
                        oid = str(row["order_id"])
                        self.viewed_orders[oid] = {
                            "order_id": oid,
                            "status": row.get("status"),
                            "paid_amount_minor": row.get("paid_amount_minor"),
                            "ordered_at": row.get("ordered_at"),
                            "turn": turn_index,
                            "refs": [r for r in refs if oid in r] or refs[:3],
                            "scope": "owned_orders",
                        }
            elif tname in {"draft_after_sales", "submit_after_sales", "get_after_sales_request"} and isinstance(data, dict):
                did = str(data.get("draft_id") or data.get("request_id") or "")
                if did:
                    self.after_sales[did] = {
                        "request_id": did,
                        "order_id": data.get("order_id"),
                        "action": data.get("action"),
                        "state": data.get("state") or data.get("status"),
                        "turn": turn_index,
                        "refs": refs[:2],
                        "scope": "owned_orders",
                    }
            elif scope == "owned_follows" and data is not None:
                self.followed_stores = {"summary": str(data)[:180], "turn": turn_index, "refs": refs[:4], "scope": "owned_follows"}

        self.active_constraints = self.active_constraints[-6:]

    def scrub_privacy(self, *, allow_order_reads: bool, allow_follow_reads: bool) -> None:
        if not allow_order_reads:
            self.viewed_orders.clear()
            self.after_sales.clear()
        if not allow_follow_reads:
            self.followed_stores.clear()

    def all_refs(self) -> set[str]:
        refs: set[str] = set()
        for entry in (*self.viewed_products.values(), *self.viewed_orders.values(), *self.after_sales.values()):
            refs.update(entry.get("refs") or ())
        refs.update(self.followed_stores.get("refs") or ())
        return refs

    async def summarize_folded_turns_async(
        self,
        evicted_turns: Sequence[tuple[dict[str, Any], int]],
        model: Any,
    ) -> list[dict[str, Any]]:
        """Incrementally distill soft constraints & rejected options via LLM when turns leave recent_window."""
        if not evicted_turns or model is None or not hasattr(model, "complete_json_async"):
            return []

        dialogue_lines: list[str] = []
        for turn, t_idx in evicted_turns:
            is_priv = bool(turn.get("contains_private_context") or turn.get("contains_follow_context"))
            for msg in turn.get("messages", ()):
                role = msg.get("role")
                if role not in {"user", "assistant"}:
                    continue
                if is_priv and role == "assistant":
                    # Never feed private order/follow assistant readouts into public rolling prose summary.
                    continue
                text = _ORDER_ID_REDACT_RE.sub("[ORDER]", str(msg.get("content") or "").strip())
                if text:
                    dialogue_lines.append(f"[Turn {t_idx} {role}] {text[:360]}")

        if not dialogue_lines:
            return []

        user_payload = {
            "previous_soft_constraints": self.soft_constraints,
            "previous_rejected_items": self.rejected_items,
            "previous_narrative_note": self.narrative_note,
            "newly_evicted_dialogue": dialogue_lines,
        }
        try:
            parsed = await model.complete_json_async(
                _LLM_SUMMARY_SYSTEM_PROMPT,
                json.dumps(user_payload, ensure_ascii=False),
                max_tokens=320,
                timeout=15.0,
            )
        except Exception:
            return []

        if not isinstance(parsed, dict):
            return []

        sc = [
            _ORDER_ID_REDACT_RE.sub("[ORDER]", str(x).strip())[:110]
            for x in (parsed.get("soft_constraints") or ())
            if isinstance(x, str) and str(x).strip()
        ]
        rj = [
            _ORDER_ID_REDACT_RE.sub("[ORDER]", str(x).strip())[:110]
            for x in (parsed.get("rejected_items") or ())
            if isinstance(x, str) and str(x).strip()
        ]
        note = _ORDER_ID_REDACT_RE.sub("[ORDER]", str(parsed.get("narrative_note") or "").strip())[:240]

        if sc:
            self.soft_constraints = list(dict.fromkeys(sc))[:6]
        if rj:
            self.rejected_items = list(dict.fromkeys(rj))[:4]
        if note:
            self.narrative_note = note
        self.llm_summary_count += 1

        durable: list[dict[str, Any]] = []
        for row in parsed.get("durable_preferences") or ():
            if not isinstance(row, dict):
                continue
            ns = str(row.get("namespace") or "").strip()
            mk = str(row.get("mem_key") or "").strip()[:48]
            val = row.get("value")
            if ns in UserMemoryStore.VALID_NAMESPACES and mk and val not in (None, ""):
                try:
                    conf = max(0.5, min(0.95, float(row.get("confidence", 0.85))))
                except (TypeError, ValueError):
                    conf = 0.85
                durable.append({"namespace": ns, "mem_key": mk, "value": val, "confidence": conf})
        return durable

    def to_context_block(self, max_tokens: int = 550) -> dict[str, Any] | None:
        if (
            not self.viewed_products
            and not self.viewed_orders
            and not self.after_sales
            and not self.followed_stores
            and not self.active_constraints
            and not self.soft_constraints
            and not self.rejected_items
            and not self.narrative_note
        ):
            return None
        summary: dict[str, Any] = {
            "folded_turns": self.folded_turn_count,
            "constraints": self.active_constraints,
            "recent_products": list(self.viewed_products.values())[-5:],
            "recent_orders": list(self.viewed_orders.values())[-4:],
            "after_sales": list(self.after_sales.values())[-3:],
        }
        if self.soft_constraints:
            summary["soft_constraints"] = list(self.soft_constraints)
        if self.rejected_items:
            summary["rejected_items"] = list(self.rejected_items)
        if self.narrative_note:
            summary["goal_summary"] = self.narrative_note
        if self.followed_stores:
            summary["followed_stores"] = self.followed_stores
        encoded = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
        while estimate_tokens(encoded) > max_tokens and len(summary["recent_products"]) > 1:
            summary["recent_products"] = summary["recent_products"][1:]
            encoded = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
        while estimate_tokens(encoded) > max_tokens and summary.get("soft_constraints") and len(summary["soft_constraints"]) > 2:
            summary["soft_constraints"] = summary["soft_constraints"][1:]
            encoded = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
        return {"role": "system", "content": "[Session Rolling Memory]\n" + encoded}

    def to_dict(self) -> dict[str, Any]:
        return {
            "viewed_products": self.viewed_products,
            "viewed_orders": self.viewed_orders,
            "after_sales": self.after_sales,
            "followed_stores": self.followed_stores,
            "active_constraints": self.active_constraints,
            "soft_constraints": self.soft_constraints,
            "rejected_items": self.rejected_items,
            "narrative_note": self.narrative_note,
            "llm_summary_count": self.llm_summary_count,
            "folded_turn_count": self.folded_turn_count,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> ConversationSummary:
        if not raw:
            return cls()
        return cls(
            viewed_products=dict(raw.get("viewed_products") or {}),
            viewed_orders=dict(raw.get("viewed_orders") or {}),
            after_sales=dict(raw.get("after_sales") or {}),
            followed_stores=dict(raw.get("followed_stores") or {}),
            active_constraints=list(raw.get("active_constraints") or []),
            soft_constraints=list(raw.get("soft_constraints") or []),
            rejected_items=list(raw.get("rejected_items") or []),
            narrative_note=str(raw.get("narrative_note") or ""),
            llm_summary_count=int(raw.get("llm_summary_count") or 0),
            folded_turn_count=int(raw.get("folded_turn_count") or 0),
        )


@dataclass
class EpisodicCardIndex:
    """Tier 2 episodic memory indexing every item/order observed in the session for cross-turn recall."""

    cards: dict[str, dict[str, Any]] = field(default_factory=dict)

    def index_turn(self, turn: dict[str, Any], turn_index: int) -> None:
        for msg in turn.get("messages", ()):
            if msg.get("role") != "tool":
                continue
            tname = str(msg.get("name") or "")
            try:
                payload = json.loads(msg.get("content") or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict) or payload.get("status") not in {"ok", "ineligible"}:
                continue
            refs = [str(r) for r in (payload.get("evidence_refs") or ())]
            scope = _scope_for_tool(tname, refs)
            data = payload.get("data")
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        self._add_record(tname, item, refs, scope, turn_index)
            elif isinstance(data, dict):
                self._add_record(tname, data, refs, scope, turn_index)

    def _add_record(self, tool_name: str, item: dict[str, Any], refs: list[str], scope: str, turn_index: int) -> None:
        if item.get("product_id"):
            cid = f"prod:{item['product_id']}"
            pid = str(item["product_id"])
            title = str(item.get("title") or pid)[:140]
            price = item.get("price")
            feats = " ".join(str(f) for f in (item.get("features") or [])[:2])[:220]
            summary = f"{title} | price={price} {item.get('currency', 'USD')} | {feats}".strip()
            item_refs = [r for r in refs if pid in r] or refs[:3]
            kind = "product"
        elif item.get("order_id"):
            oid = str(item["order_id"])
            cid = f"order:{oid}"
            summary = f"Order {oid} status={item.get('status')} placed={item.get('ordered_at')} paid_minor={item.get('paid_amount_minor')}"
            item_refs = [r for r in refs if oid in r] or refs[:3]
            kind = "order"
            title = oid
        else:
            return
        self.cards[cid] = {
            "card_id": cid,
            "kind": kind,
            "tool": tool_name,
            "title": title,
            "summary": summary,
            "refs": item_refs,
            "scope": scope,
            "turn": turn_index,
            "terms": sorted(_query_terms(summary)),
        }

    def scrub_privacy(self, *, allow_order_reads: bool, allow_follow_reads: bool) -> None:
        self.cards = {
            cid: card
            for cid, card in self.cards.items()
            if (allow_order_reads or card.get("scope") != "owned_orders")
            and (allow_follow_reads or card.get("scope") != "owned_follows")
        }

    def recall(
        self,
        query: str,
        *,
        exclude_refs: set[str] = frozenset(),
        allow_order_reads: bool = False,
        allow_follow_reads: bool = False,
        top_k: int = 3,
    ) -> tuple[list[dict[str, Any]], set[str]]:
        q_terms = _query_terms(query)
        if not q_terms or not self.cards:
            return [], set()

        scored: list[tuple[float, dict[str, Any]]] = []
        for card in self.cards.values():
            scope = card.get("scope", "public")
            if scope == "owned_orders" and not allow_order_reads:
                continue
            if scope == "owned_follows" and not allow_follow_reads:
                continue
            card_refs = set(card.get("refs") or ())
            if card_refs and card_refs.issubset(exclude_refs):
                continue
            c_terms = set(card.get("terms") or ())
            overlap = len(q_terms & c_terms)
            if overlap <= 0:
                continue
            score = overlap + 0.01 * float(card.get("turn") or 0)
            scored.append((score, card))

        scored.sort(key=lambda item: (-item[0], item[1]["card_id"]))
        picked = [
            {k: v for k, v in card.items() if k != "terms"}
            for _, card in scored[: max(0, top_k)]
        ]
        recalled_refs = {r for c in picked for r in (c.get("refs") or ())}
        return picked, recalled_refs

    def to_dict(self) -> dict[str, Any]:
        return {"cards": self.cards}

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> EpisodicCardIndex:
        if not raw:
            return cls()
        return cls(cards=dict(raw.get("cards") or {}))


def extract_inferred_memories(user_text: str) -> list[dict[str, Any]]:
    """Conservatively extract durable device models or language preferences from user text."""
    text = (user_text or "").strip()
    if not text:
        return []
    found: list[dict[str, Any]] = []
    for pat in _DEVICE_PATTERNS:
        m = pat.search(text)
        if m:
            found.append(
                {
                    "namespace": "device_model",
                    "mem_key": "primary_device",
                    "value": m.group(1).strip(),
                    "confidence": 0.85,
                }
            )
            break
    cjk_count = len(_CJK_RE.findall(text))
    if cjk_count >= 4:
        found.append({"namespace": "language", "mem_key": "preferred_lang", "value": "zh", "confidence": 0.9})
    return found


class UserMemoryStore:
    """Tier 3 cross-session multi-dimensional SQLite user memory with provenance and conflict control."""

    VALID_NAMESPACES = frozenset(
        {"budget", "device_model", "size_fit", "brand_preference", "avoid_material", "language"}
    )
    VALID_SOURCES = frozenset({"explicit_user_setting", "conversation_inferred"})

    def __init__(self, db_path: Path, *, clock=None):
        self.path = Path(db_path).resolve()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS user_memories (
                    owner_hash TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    mem_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source_session_id TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    PRIMARY KEY (owner_hash, namespace, mem_key)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _now(self) -> datetime:
        now = self.clock()
        if now.utcoffset() is None:
            raise ValueError("Clock must be timezone-aware")
        return now.astimezone(timezone.utc)

    def upsert(
        self,
        owner_id: str,
        namespace: str,
        mem_key: str,
        value: Any,
        *,
        source: str = "explicit_user_setting",
        confidence: float = 1.0,
        session_id: str = "",
        ttl_days: int = 90,
        expected_revision: str | None = None,
    ) -> tuple[str, bool]:
        """Insert or update one memory entry; inferred entries never clobber active explicit settings."""
        if namespace not in self.VALID_NAMESPACES:
            raise ValueError(f"Invalid memory namespace: {namespace!r}")
        if source not in self.VALID_SOURCES:
            raise ValueError(f"Invalid memory source: {source!r}")
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        key_owner = owner_hash(owner_id)
        now = self._now()
        exp = now + timedelta(days=max(1, min(365, int(ttl_days))))
        rev = uuid4().hex

        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT source, revision, expires_at FROM user_memories WHERE owner_hash=? AND namespace=? AND mem_key=?",
                (key_owner, namespace, mem_key),
            ).fetchone()
            if expected_revision is not None and (row[1] if row else None) != expected_revision:
                raise ValueError("Memory revision conflict")
            if row is not None:
                existing_source, existing_rev, existing_exp = row
                still_active = datetime.fromisoformat(existing_exp) > now
                if still_active and existing_source == "explicit_user_setting" and source == "conversation_inferred":
                    return existing_rev, False
            db.execute(
                """
                INSERT INTO user_memories
                (owner_hash, namespace, mem_key, value_json, source, confidence, source_session_id, revision, updated_at, expires_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(owner_hash, namespace, mem_key) DO UPDATE SET
                    value_json=excluded.value_json,
                    source=excluded.source,
                    confidence=excluded.confidence,
                    source_session_id=excluded.source_session_id,
                    revision=excluded.revision,
                    updated_at=excluded.updated_at,
                    expires_at=excluded.expires_at
                """,
                (
                    key_owner,
                    namespace,
                    mem_key,
                    json.dumps(value, ensure_ascii=False),
                    source,
                    float(confidence),
                    session_id,
                    rev,
                    now.isoformat(),
                    exp.isoformat(),
                ),
            )
        return rev, True

    def inspect_active(self, owner_id: str) -> list[dict[str, Any]]:
        if not isinstance(owner_id, str) or not owner_id.strip():
            return []
        key_owner = owner_hash(owner_id)
        now = self._now()
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT namespace, mem_key, value_json, source, confidence, source_session_id, revision, updated_at, expires_at
                FROM user_memories WHERE owner_hash=? ORDER BY updated_at DESC
                """,
                (key_owner,),
            ).fetchall()
        active: list[dict[str, Any]] = []
        for ns, mk, vj, src, conf, sid, rev, upd, exp in rows:
            if datetime.fromisoformat(exp) <= now:
                continue
            active.append(
                {
                    "namespace": ns,
                    "mem_key": mk,
                    "value": json.loads(vj),
                    "source": src,
                    "confidence": conf,
                    "source_session_id": sid,
                    "revision": rev,
                    "updated_at": upd,
                    "expires_at": exp,
                }
            )
        return active

    def forget(self, owner_id: str, namespace: str, mem_key: str) -> bool:
        key_owner = owner_hash(owner_id)
        with closing(self._connect()) as db, db:
            changed = db.execute(
                "DELETE FROM user_memories WHERE owner_hash=? AND namespace=? AND mem_key=?",
                (key_owner, namespace, mem_key),
            ).rowcount
        return changed > 0

    def forget_all(self, owner_id: str) -> int:
        key_owner = owner_hash(owner_id)
        with closing(self._connect()) as db, db:
            changed = db.execute("DELETE FROM user_memories WHERE owner_hash=?", (key_owner,)).rowcount
        return int(changed)
