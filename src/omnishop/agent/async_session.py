"""Canonical async shopping session with SQLite persistence, privacy guards, and unified runtime hooks."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Awaitable, Callable
from uuid import uuid4
from zoneinfo import ZoneInfo

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.catalog_context import PROJECTION_VERSION, project_catalog_context
from omnishop.agent.catalog_tasks import (
    TASK_OBSERVATION,
    catalog_hard_conditions,
    continue_catalog_task,
    update_catalog_tasks,
)
from omnishop.agent.harness import (
    HISTORY_TURNS,
    prepare_catalog_search,
    private_follow_history,
    private_history,
    remembered_result,
)
from omnishop.agent.knowledge import DEFAULT_GUIDES, OPEN_QUERY_WORD_FILTER, knowledge_inventory, search_buying_knowledge
from omnishop.agent.memory import (
    ConversationSummary,
    EpisodicCardIndex,
    UserMemoryStore,
    extract_inferred_memories,
)
from omnishop.agent.model import FINAL_REPLY_CONTEXT_VERSION, POLICY, RUNTIME_CONTEXT_HEADER, final_reply_request
from omnishop.agent.price_history import PriceHistory
from omnishop.agent.shopping_tools import ShoppingTools
from omnishop.agent.store_arrivals import StoreArrivals
from omnishop.agent.tool_router import compact_policy_for_tools, route_tools
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.agent.tools import AccessContext, Catalog, Orders, resolve_order_period
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex
from omnishop.retrieval.catalog_metadata_index import CatalogMetadataIndex
from omnishop.retrieval.order_index import OrderIndex
from omnishop.runtime.agent_loop import (
    LoopHooks,
    Reply,
    default_project_context,
    default_validate_reply,
    tool_message,
)
from omnishop.runtime.artifacts import digest
from omnishop.runtime.async_loop import AsyncAgentLoop
from omnishop.runtime.context_manager import ContextBudget, compress_tool_payload, pack_context_prefix_friendly
from omnishop.runtime.execution import ExecutionLimits, TurnBudget
from omnishop.runtime.step_store import owner_hash
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.tool_runner import ToolAttemptRunner
from omnishop.runtime.tracing import TraceCollector


class SQLiteSessionStore:
    """Persistent owner-scoped session history store backed by SQLite."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_hash TEXT NOT NULL,
                    history_json TEXT NOT NULL,
                    memory_json TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cols = {r[1] for r in db.execute("PRAGMA table_info(sessions)").fetchall()}
            if "memory_json" not in cols:
                db.execute("ALTER TABLE sessions ADD COLUMN memory_json TEXT")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _owner_key(self, owner_id: str | None) -> str:
        return owner_hash(owner_id) if isinstance(owner_id, str) and owner_id.strip() else "anon"

    def load_state(self, session_id: str, owner_id: str | None) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        expected = self._owner_key(owner_id)
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT owner_hash, history_json, memory_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return [], None
        stored_owner, raw_json, mem_json = row
        if stored_owner != expected:
            raise PermissionError("Session belongs to a different owner")
        entries = json.loads(raw_json)
        restored: list[dict[str, Any]] = []
        for entry in entries:
            item = dict(entry)
            item["refs"] = set(entry.get("refs") or ())
            restored.append(item)
        mem_state = json.loads(mem_json) if mem_json else None
        return restored, mem_state

    def load(self, session_id: str, owner_id: str | None) -> list[dict[str, Any]]:
        hist, _ = self.load_state(session_id, owner_id)
        return hist

    def save_state(
        self,
        session_id: str,
        owner_id: str | None,
        history: list[dict[str, Any]],
        memory_state: dict[str, Any] | None = None,
    ) -> None:
        key = self._owner_key(owner_id)
        serializable = [
            {**entry, "refs": sorted(entry.get("refs") or ())}
            for entry in history[-HISTORY_TURNS:]
        ]
        now = datetime.now(timezone.utc).isoformat()
        mem_raw = json.dumps(memory_state, ensure_ascii=False) if memory_state is not None else None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT owner_hash FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if existing is not None and existing[0] != key:
                raise PermissionError("Session belongs to a different owner")
            db.execute(
                """
                INSERT INTO sessions (session_id, owner_hash, history_json, memory_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    history_json = excluded.history_json,
                    memory_json = excluded.memory_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, key, json.dumps(serializable, ensure_ascii=False), mem_raw, now),
            )

    def save(self, session_id: str, owner_id: str | None, history: list[dict[str, Any]]) -> None:
        self.save_state(session_id, owner_id, history, None)


@dataclass
class TurnOutcome:
    """Unified turn return value compatible with both eval_kit dicts and sse_gateway Reply views."""

    reply: Reply
    model_calls: list[dict[str, Any]] = field(default_factory=list)
    execution_events: list[dict[str, Any]] = field(default_factory=list)
    trace_summary: dict[str, Any] = field(default_factory=dict)
    routing_fallback: bool = False
    parallel_batches: int = 0
    tools_injected: int = 0
    route_decision: dict[str, Any] | None = None

    @property
    def status(self) -> str:
        return self.reply.status

    @property
    def text(self) -> str:
        return self.reply.text

    @property
    def citations(self) -> list[str]:
        return list(self.reply.citations)

    @property
    def diagnostics(self) -> dict[str, Any]:
        diag = dict(self.reply.diagnostics)
        diag.setdefault("trace_summary", self.trace_summary)
        if self.route_decision is not None:
            diag.setdefault("route", self.route_decision)
        return diag


class AsyncShoppingSession:
    """Canonical async shopping & after-sales session shared by SSE gateway, CLI, and eval_kit."""

    def __init__(
        self,
        *,
        catalog: Catalog,
        orders: Orders,
        access: AccessContext,
        model: Any,
        after_sales: AfterSales | None = None,
        price_history: PriceHistory | None = None,
        store_arrivals: StoreArrivals | None = None,
        knowledge_path: Path | None = None,
        review_date: date | None = None,
        semantic_reranker: Any = None,
        session_id: str | None = None,
        session_store: SQLiteSessionStore | None = None,
        limits: ExecutionLimits | None = None,
        allow_writes: bool = True,
        enable_self_correction: bool = True,
        recent_window: int = 4,
        enable_three_tier_memory: bool = True,
        context_budget: ContextBudget | None = None,
        prefix_cache_friendly: bool = True,
        user_memory_store: UserMemoryStore | None = None,
        use_context_projection: bool = True,
        legacy_history_turns: int = HISTORY_TURNS,
        max_reply_repairs: int = 2,
        enable_llm_memory_summary: bool = True,
    ):
        self.catalog = catalog
        self.orders = orders
        self.access = access
        self.model = model
        self.after_sales = after_sales
        self.price_history = price_history
        self.store_arrivals = store_arrivals
        self.knowledge_path = Path(knowledge_path) if knowledge_path else DEFAULT_GUIDES
        self.review_date = review_date
        self.semantic_reranker = semantic_reranker
        self.session_id = session_id or uuid4().hex
        self.session_store = session_store
        self.limits = limits or ExecutionLimits(
            max_model_calls=8,
            max_tool_calls=6,
            max_model_attempts=3,
            max_seconds=90,
        )
        self.enable_self_correction = enable_self_correction
        self.recent_window = max(1, int(recent_window))
        self.enable_three_tier_memory = enable_three_tier_memory
        self.context_budget = context_budget or ContextBudget()
        self.prefix_cache_friendly = prefix_cache_friendly
        self.user_memory_store = user_memory_store
        self.use_context_projection = use_context_projection
        self.legacy_history_turns = max(1, int(legacy_history_turns))
        self.max_reply_repairs = max(1, int(max_reply_repairs))
        self.enable_llm_memory_summary = enable_llm_memory_summary

        if self.session_store is not None:
            hist, mem_state = self.session_store.load_state(self.session_id, self.access.user_id)
        else:
            hist, mem_state = [], None
        self.history: list[dict[str, Any]] = hist
        if mem_state:
            self.summary = ConversationSummary.from_dict(mem_state.get("summary"))
            self.episodic = EpisodicCardIndex.from_dict(mem_state.get("episodic"))
            self.total_turns_completed = int(mem_state.get("total_turns_completed") or len(hist))
        else:
            self.summary = ConversationSummary()
            self.episodic = EpisodicCardIndex()
            self.total_turns_completed = len(hist)

        self.executor = ToolExecutor(
            TOOL_REGISTRY,
            {name: (lambda args, n=name: self._tools().execute(n, args)) for name in TOOL_REGISTRY.specs},
            allow_writes=allow_writes,
        )
        self.runner = ToolAttemptRunner(self.executor)

    def _access_dict(self) -> dict[str, Any]:
        return {
            "owner_id": self.access.user_id,
            "order_read_granted": self.access.allow_order_reads,
            "follow_read_granted": self.access.allow_follow_reads,
        }

    def _prune_revoked_history(self) -> None:
        if not self.access.allow_order_reads:
            self.history = [t for t in self.history if not private_history(t)]
        if not self.access.allow_follow_reads:
            self.history = [t for t in self.history if not private_follow_history(t)]
        self.summary.scrub_privacy(
            allow_order_reads=bool(self.access.allow_order_reads),
            allow_follow_reads=bool(self.access.allow_follow_reads),
        )
        self.episodic.scrub_privacy(
            allow_order_reads=bool(self.access.allow_order_reads),
            allow_follow_reads=bool(self.access.allow_follow_reads),
        )

    def _tools(self) -> ShoppingTools:
        day = self.review_date or date.today()
        review = {
            "review_date": day.isoformat(),
            "review_date_basis": "pinned_replay" if self.review_date is not None else "turn_clock",
        }
        k_search = partial(
            search_buying_knowledge,
            path=self.knowledge_path,
            today=day,
            open_query_policy=OPEN_QUERY_WORD_FILTER,
            semantic_reranker=self.semantic_reranker,
        )
        return ShoppingTools(
            self.catalog,
            self.orders,
            self.access,
            after_sales=self.after_sales,
            knowledge_search=k_search,
            knowledge_review=review,
            price_history=self.price_history,
            store_arrivals=self.store_arrivals,
        )

    def confirm_target(self, target: dict[str, Any]) -> bool:
        if self.after_sales is None:
            return False
        with closing(sqlite3.connect(self.after_sales.database)) as db:
            rows = db.execute(
                "SELECT id, payload FROM requests WHERE owner=? AND order_id=? AND line_no=? AND status='draft'",
                (self.access.user_id, target["order_id"], target["line_no"]),
            ).fetchall()
        for draft_id, raw in rows:
            if json.loads(raw).get("action") == target["action"]:
                return bool(self.after_sales.confirm(self.access, draft_id))
        return False

    async def run_turn(
        self,
        message: str,
        *,
        route_tools_flag: bool | None = None,
        route_tools: bool | None = None,
        parallel_tools: bool = True,
        on_event: Callable[[dict[str, Any]], Awaitable[Any] | Any] | None = None,
        model: Any = None,
    ) -> TurnOutcome:
        use_route = route_tools if route_tools is not None else (True if route_tools_flag is None else route_tools_flag)
        active_model = model or self.model
        tracer = TraceCollector()
        self._prune_revoked_history()
        authorized = self.executor.discover(**self._access_dict())

        route_fn = globals()["route_tools"]
        with tracer.span("route"):
            if use_route:
                dec = route_fn(message, authorized, history=self.history)
                active_tools = dec.selected_tools
                fallback_tools = authorized
                route_diag = {
                    "groups": list(dec.groups),
                    "confidence": dec.confidence,
                    "fallback_to_all": dec.fallback_to_all,
                    "pruned_count": dec.pruned_count,
                    "route_ms": dec.route_ms,
                }
            else:
                dec = None
                active_tools = authorized
                fallback_tools = None
                route_diag = None

        if on_event is not None and route_diag is not None:
            maybe = on_event({"type": "route", "data": route_diag})
            if hasattr(maybe, "__await__"):
                await maybe

        permitted = TOOL_REGISTRY.get("search_orders").allows(
            owner_id=self.access.user_id,
            order_read_granted=self.access.allow_order_reads,
        )
        day = self.review_date or date.today()
        k_inv = knowledge_inventory(self.knowledge_path, today=day) | {
            "review_date": day.isoformat(),
            "review_date_basis": "pinned_replay" if self.review_date is not None else "turn_clock",
        }

        def _runtime_ctx(selected: dict[str, dict]) -> dict[str, Any]:
            ctx: dict[str, Any] = {
                "authorized_tools": sorted(selected),
                "order_read_granted": permitted,
                "reference_at": self.access.reference_at.isoformat(),
                "simulated_price_history_configured": self.price_history is not None,
                "simulated_store_activity_configured": self.store_arrivals is not None,
                "timezone": str(self.access.timezone),
            }
            if "search_catalog" in selected or not use_route:
                ctx["catalog_domains"] = sorted(self.catalog.paths)
            if "search_buying_knowledge" in selected or not use_route:
                ctx["knowledge_inventory"] = k_inv
            return ctx

        def build_policy(selected: dict[str, dict]) -> str:
            base = compact_policy_for_tools(selected) if use_route else POLICY
            if self.prefix_cache_friendly:
                return base
            return base + RUNTIME_CONTEXT_HEADER + json.dumps(_runtime_ctx(selected), ensure_ascii=False, separators=(",", ":"))

        static_policy = build_policy(active_tools)
        user_msg: dict[str, Any] = {"role": "user", "content": message}
        host_msgs: list[dict[str, Any]] = []
        catalog_tasks = self.history[-1].get("catalog_tasks", []) if (self.history and self.use_context_projection) else []
        if catalog_tasks:
            host_msgs.append(tool_message(TASK_OBSERVATION, {"status": "ok", "data": catalog_tasks, "evidence_refs": []}))

        recalled_refs: set[str] = set()
        if self.enable_three_tier_memory:
            recent_slice = self.history[-self.recent_window :]
            recent_refs = {r for t in recent_slice for r in (t.get("refs") or ())}
            recalled_cards, recalled_refs = self.episodic.recall(
                message,
                exclude_refs=recent_refs,
                allow_order_reads=bool(self.access.allow_order_reads),
                allow_follow_reads=bool(self.access.allow_follow_reads),
                top_k=3,
            )
            if self.prefix_cache_friendly:
                host_msgs.append(
                    tool_message(
                        "host_runtime_context",
                        {"status": "ok", "data": _runtime_ctx(active_tools), "evidence_refs": []},
                    )
                )
            summary_block = self.summary.to_context_block(max_tokens=550)
            if summary_block is not None:
                host_msgs.append(
                    tool_message(
                        "host_session_memory",
                        {"status": "ok", "data": summary_block["content"], "evidence_refs": sorted(self.summary.all_refs())},
                    )
                )
            if recalled_cards:
                host_msgs.append(
                    tool_message(
                        "host_recalled_memory",
                        {"status": "ok", "data": recalled_cards, "evidence_refs": sorted(recalled_refs)},
                    )
                )
            if self.user_memory_store is not None and self.access.user_id:
                profile = self.user_memory_store.inspect_active(self.access.user_id)
                if profile:
                    host_msgs.append(
                        tool_message(
                            "host_user_profile",
                            {
                                "status": "ok",
                                "data": [
                                    {"namespace": row["namespace"], "key": row["mem_key"], "value": row["value"]}
                                    for row in profile[:6]
                                ],
                                "evidence_refs": [],
                            },
                        )
                    )
            turn_msgs = [*host_msgs, user_msg]
            packed = pack_context_prefix_friendly(
                static_policy,
                self.history,
                turn_msgs,
                dynamic_context_blocks=(),
                budget=self.context_budget,
                recent_window=self.recent_window,
            )
            prior = packed.messages[: len(packed.messages) - len(turn_msgs)]
            avail_refs = set(packed.evidence_refs) | recalled_refs | self.summary.all_refs()
            static_prefix_sha = packed.static_prefix_sha256
            context_tokens = packed.token_breakdown.get("total_tokens", 0)
        else:
            turn_msgs = [*host_msgs, user_msg]
            prior = [m for t in self.history for m in t["messages"]]
            avail_refs = {r for t in self.history for r in t["refs"]}
            from hashlib import sha256 as _sha256

            static_prefix_sha = _sha256(static_policy.encode("utf-8")).hexdigest()
            context_tokens = 0

        policy = static_policy

        seen: set[tuple[str, str]] = set()
        active_search_tasks: dict[Any, dict] = {}
        pending_meta: dict[int, dict[str, Any]] = {}
        evicted_for_llm: list[tuple[dict[str, Any], int]] = []

        def prepare_tool_call(name, requested, event):
            args, retained, task, continued, revised = requested, {}, None, None, set()
            if name == "search_catalog":
                try:
                    if ref := requested.get("continue_from"):
                        continued = {row["reference"]: row for row in catalog_tasks}.get(ref)
                        args, retained, revised = continue_catalog_task(args, continued)
                    task, args, same_turn = prepare_catalog_search(
                        args,
                        active_search_tasks,
                        continued_task=continued["task_id"] if continued else None,
                        revised=revised,
                    )
                    retained.update(same_turn)
                except ValueError as err:
                    return args, {"status": "invalid_arguments", "hint": str(err)}
            elif name in {"search_orders", "analyze_orders"} and "period" in requested:
                args = {k: v for k, v in requested.items() if k != "period"}
                args.update(resolve_order_period(self.access, requested["period"]))
            filters = catalog_hard_conditions(args) if name == "search_catalog" else None
            pending_meta[id(event)] = {"task": task, "continued": continued, "retained": retained, "filters": filters}
            fp = (name, json.dumps(args, sort_keys=True))
            if fp in seen:
                return args, {"status": "duplicate_call"}
            seen.add(fp)
            return args, None

        def after_tool_call(name, requested, args, result, event):
            meta = pending_meta.pop(id(event), {})
            if name == "search_catalog" and result.get("status") in {"ok", "no_match", "unavailable"} and "filters" in meta:
                task, continued, filters = meta["task"], meta["continued"], meta["filters"]
                active = active_search_tasks.get(task, {})
                tid = continued["task_id"] if continued else active.get("_task_id") or f"search_{uuid4().hex}"
                parent = continued["reference"] if continued else active.get("_previous_reference")
                active_search_tasks[task] = (filters or {}) | {"_task_id": tid, "_previous_reference": parent}
                if result.get("status") in {"ok", "no_match"}:
                    result["search_conditions"] = {"search_task": task, **(filters or {})}
                    result["catalog_task"] = {
                        "reference": f"search_{uuid4().hex}",
                        "task_id": tid,
                        "previous_reference": parent,
                        "domain": args["domain"],
                        "conditions": filters or {},
                        "product_ids": [c["product_id"] for c in result.get("data", [])],
                    }
            if name in {"search_orders", "analyze_orders"} and "period" in requested and "start" in args and "end" in args:
                result["resolved_period"] = {"period": requested["period"], "start": args["start"], "end": args["end"]}
            if self.enable_three_tier_memory and name not in {"search_catalog", "get_product_evidence"}:
                compressed = compress_tool_payload(
                    result,
                    max_tokens=self.context_budget.max_tool_tokens,
                    query_terms=message.split(),
                )
                if compressed is not result and compressed.get("compressed"):
                    result.clear()
                    result.update(compressed)
            return None

        def on_complete(decision, visible_turn):
            vis_mem = [
                (e["name"], remembered_result(e["name"], json.loads(e["content"])))
                for e in visible_turn
                if e.get("role") == "tool" and TOOL_REGISTRY.get(e.get("name"))
            ]
            vis_mem = [(n, item) for n, item in vis_mem if item is not None]
            retained = [
                user_msg,
                *(tool_message(n, item) for n, item in vis_mem),
                {"role": "assistant", "content": decision["text"]},
            ]
            ret_refs = {r for _, item in vis_mem for r in item.get("evidence_refs", [])}
            prev_ct = self.history[-1].get("catalog_tasks", []) if self.history else []
            ct = update_catalog_tasks(prev_ct, retained)
            entry: dict[str, Any] = {
                "messages": retained,
                "refs": ret_refs,
            }
            if private_history({"messages": retained, "refs": ret_refs}):
                entry["contains_private_context"] = True
            if private_follow_history({"messages": retained, "refs": ret_refs}):
                entry["contains_follow_context"] = True
            if ct:
                entry["catalog_tasks"] = ct

            self.history.append(entry)
            if self.enable_three_tier_memory:
                self.total_turns_completed += 1
                self.episodic.index_turn(entry, self.total_turns_completed)
                while len(self.history) > self.recent_window:
                    evicted = self.history.pop(0)
                    evicted_idx = self.total_turns_completed - len(self.history)
                    self.summary.fold_turn(evicted, evicted_idx)
                    evicted_for_llm.append((evicted, evicted_idx))
                if self.user_memory_store is not None and self.access.user_id:
                    for mem in extract_inferred_memories(message):
                        self.user_memory_store.upsert(
                            self.access.user_id,
                            mem["namespace"],
                            mem["mem_key"],
                            mem["value"],
                            source="conversation_inferred",
                            confidence=mem["confidence"],
                            session_id=self.session_id,
                        )
            else:
                self.history = self.history[-self.legacy_history_turns:]

            if self.session_store is not None:
                mem_state = (
                    {
                        "summary": self.summary.to_dict(),
                        "episodic": self.episodic.to_dict(),
                        "total_turns_completed": self.total_turns_completed,
                    }
                    if self.enable_three_tier_memory
                    else None
                )
                self.session_store.save_state(self.session_id, self.access.user_id, self.history, mem_state)

        loop = AsyncAgentLoop(
            active_model,
            TOOL_REGISTRY,
            self.runner,
            self.limits,
            hooks=LoopHooks(
                prepare_tool_call=prepare_tool_call,
                after_tool_call=after_tool_call,
                project_context=project_catalog_context if self.use_context_projection else default_project_context,
                summarize_tool_result=remembered_result,
                validate_reply=default_validate_reply,
                build_reply_request=final_reply_request,
                context_projection_version=PROJECTION_VERSION,
                reply_context_version=FINAL_REPLY_CONTEXT_VERSION,
            ),
            parallel_read_tools=parallel_tools,
            enable_self_correction=self.enable_self_correction,
            max_reply_repairs=self.max_reply_repairs,
        )
        model_calls: list[dict[str, Any]] = []
        execution_events: list[dict[str, Any]] = []
        reply = await loop.run_steps(
            {
                "policy": policy,
                "messages": prior,
                "turn": turn_msgs,
                "available_refs": sorted(avail_refs),
                "refs": [],
                "trace": [],
                "seen": [],
                "memory": [],
                "step": 0,
            },
            budget=TurnBudget(self.limits),
            tools=active_tools,
            fallback_tools=fallback_tools,
            policy_builder=build_policy,
            access_provider=self._access_dict,
            model_calls=model_calls,
            execution_events=execution_events,
            tracer=tracer,
            on_event=on_event,
            on_complete=on_complete,
        )
        trace_summary = dict(reply.diagnostics.get("trace_summary") or tracer.summary_ms())
        if evicted_for_llm and self.enable_three_tier_memory and self.enable_llm_memory_summary:
            with tracer.span("memory_llm_summary"):
                durable_prefs = await self.summary.summarize_folded_turns_async(evicted_for_llm, active_model)
            if durable_prefs and self.user_memory_store is not None and self.access.user_id:
                for pref in durable_prefs:
                    self.user_memory_store.upsert(
                        self.access.user_id,
                        pref["namespace"],
                        pref["mem_key"],
                        pref["value"],
                        source="conversation_inferred",
                        confidence=pref["confidence"],
                        session_id=self.session_id,
                    )
            if self.session_store is not None:
                self.session_store.save_state(
                    self.session_id,
                    self.access.user_id,
                    self.history,
                    {
                        "summary": self.summary.to_dict(),
                        "episodic": self.episodic.to_dict(),
                        "total_turns_completed": self.total_turns_completed,
                    },
                )
        trace_summary["static_prefix_sha256"] = static_prefix_sha
        trace_summary["context_tokens"] = context_tokens
        trace_summary["cached_input_tokens"] = sum(int(c.get("cached_input_tokens") or 0) for c in model_calls)
        return TurnOutcome(
            reply=reply,
            model_calls=model_calls,
            execution_events=execution_events,
            trace_summary=trace_summary,
            routing_fallback=bool(reply.diagnostics.get("routing_fallback_triggered")),
            parallel_batches=int(reply.diagnostics.get("parallel_batches", 0)),
            tools_injected=len(active_tools),
            route_decision=route_diag,
        )

    @classmethod
    def from_demo_dir(
        cls,
        root: Path,
        *,
        model: Any,
        session_id: str | None = None,
        owner_id: str | None = None,
        session_store: SQLiteSessionStore | None = None,
        after_sales_db: Path | None = None,
        semantic_reranker: Any = None,
    ) -> AsyncShoppingSession:
        """Instantiate an AsyncShoppingSession from the lightweight <2MB demo_data/ bundle."""
        root = Path(root).resolve()
        demo = root / "demo_data"
        index_dir = demo / "indexes"
        orders_path = demo / "orders.jsonl"
        order_db = index_dir / "orders.sqlite"
        if not order_db.is_file():
            from demo_data.build_demo_indexes import main as build_demo_indexes

            build_demo_indexes()

        orders = Orders(orders_path, index=OrderIndex(order_db, digest(orders_path)))
        shards = sorted((demo / "products").glob("products_*.jsonl"))
        hashes = {p.stem.removeprefix("products_"): digest(p) for p in shards}
        catalog = Catalog(
            shards,
            {},
            asin_index=CatalogAsinIndex(index_dir / "catalog_asin.sqlite", hashes),
            metadata_index=CatalogMetadataIndex(index_dir / "catalog_metadata.sqlite", hashes),
        )
        policy_path = demo / "commerce_policy.json"
        policy = (
            json.loads(policy_path.read_text(encoding="utf-8"))
            if policy_path.is_file()
            else {"reference_at": "2026-11-26T12:00:00+00:00", "currency": "USD"}
        )
        ref_at = datetime.fromisoformat(policy.get("reference_at", "2026-11-26T12:00:00+00:00"))
        grant = isinstance(owner_id, str) and bool(owner_id.strip())
        access = AccessContext(owner_id if grant else None, ref_at, ZoneInfo("America/New_York"), grant, grant)
        prices = PriceHistory(demo / "price_history.json") if (demo / "price_history.json").is_file() else None
        arrivals = StoreArrivals(demo / "store_activity.json") if (demo / "store_activity.json").is_file() else None
        v2_guides = root / "data/knowledge/buying_guides_v2.json"
        k_path = v2_guides if v2_guides.is_file() else (demo / "buying_guides.json")

        after_sales = None
        if after_sales_db is not None:
            after_sales = AfterSales(orders, policy, after_sales_db, price_history=prices)

        return cls(
            catalog=catalog,
            orders=orders,
            access=access,
            model=model,
            after_sales=after_sales,
            price_history=prices,
            store_arrivals=arrivals,
            knowledge_path=k_path,
            review_date=date(2026, 11, 26),
            semantic_reranker=semantic_reranker,
            session_id=session_id,
            session_store=session_store,
        )
