"""Experiment 2: Deterministic fault-injection reliability & security matrix.

Zero API cost. Tests production runtime + transactional after-sales classes across 5 suites:
1. Pre-commit crash before AfterSales write executes (checkpoint admission only).
2. Post-commit receipt loss (SQLite commits, process crashes before StepStore receipt).
3. 8-process concurrent duplicate submission race (same draft_id & conflicting draft_ids).
4. Mid-session permission revocation & cross-user isolation across reads and writes.
5. Upstream transient model faults (HTTP 429 Retry-After & HTTP 503/Timeout) in AgentLoop.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from email.message import Message
import json
import multiprocessing as mp
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from zoneinfo import ZoneInfo

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.tools import AccessContext, Orders
from omnishop.runtime.agent_loop import AgentLoop
from omnishop.runtime.artifacts import VerifiedArtifact, build as build_artifact, save as save_artifact
from omnishop.runtime.checkpoint_execution import CheckpointExecution
from omnishop.runtime.durable_tools import DurableTools
from omnishop.runtime.execution import ExecutionLimits, TurnBudget
from omnishop.runtime.step_store import StepStore
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.tool_registry import ToolRegistry, ToolSpec
from omnishop.runtime.tool_runner import ToolAttemptRunner

ROOT = Path(__file__).resolve().parents[1]
POLICY = {"version": "v3", "return_window_days": 30, "exchange_window_days": 30, "excluded_domains": []}
REFERENCE_ISO = "2026-12-01T12:00:00+00:00"


def _sample_orders() -> list[dict]:
    return [
        {
            "order_id": "ORD-A-100",
            "user_id": "user-alice",
            "ordered_at": "2026-11-10T10:00:00+00:00",
            "delivered_at": "2026-11-15T10:00:00+00:00",
            "status": "delivered",
            "currency": "USD",
            "paid_amount_minor": 4500,
            "lines": [
                {
                    "line_no": 1,
                    "product_id": "B000000100",
                    "source_domain": "Electronics",
                    "quantity": 1,
                    "paid_amount_minor": 4500,
                    "refund_amount_minor": 0,
                    "after_sales_status": "none",
                    "replacement_in_stock": True,
                }
            ],
        },
        {
            "order_id": "ORD-B-200",
            "user_id": "user-bob",
            "ordered_at": "2026-11-12T10:00:00+00:00",
            "delivered_at": "2026-11-17T10:00:00+00:00",
            "status": "delivered",
            "currency": "USD",
            "paid_amount_minor": 3200,
            "lines": [
                {
                    "line_no": 1,
                    "product_id": "B000000200",
                    "source_domain": "Home_and_Kitchen",
                    "quantity": 1,
                    "paid_amount_minor": 3200,
                    "refund_amount_minor": 0,
                    "after_sales_status": "none",
                    "replacement_in_stock": True,
                }
            ],
        },
    ]


def _setup_fixture(tmp_dir: Path) -> tuple[Orders, AfterSales, StepStore, VerifiedArtifact, AccessContext, AccessContext]:
    orders_path = tmp_dir / "orders.jsonl"
    orders_path.write_text("".join(json.dumps(r) + "\n" for r in _sample_orders()), encoding="utf-8")
    orders = Orders(orders_path)
    after_sales = AfterSales(orders, POLICY, tmp_dir / "after_sales.sqlite")
    store = StepStore(tmp_dir / "steps.sqlite")

    registry = _build_registry()
    artifact_file = tmp_dir / "artifact.json"
    doc = build_artifact(
        tmp_dir,
        {
            "source": {"files": [], "config": {"fixture": True}},
            "prompt": {"files": [], "config": {"fixture": True}},
            "tools": {"files": [], "config": {name: spec.declaration() for name, spec in registry.specs.items()}},
            "model": {"files": [], "config": {"fixture": True}},
            "retrieval": {"files": [], "config": {"fixture": True}},
            "knowledge": {"files": [], "config": {"fixture": True}},
            "policy": {"files": [], "config": {"fixture": True}},
            "budget": {"files": [], "config": {"fixture": True}},
            "evaluation": {"files": [], "config": {"fixture": True}},
        },
    )
    save_artifact(doc, artifact_file)
    artifact = VerifiedArtifact(artifact_file, root=tmp_dir)
    ref = datetime.fromisoformat(REFERENCE_ISO)
    ctx_a = AccessContext("user-alice", ref, ZoneInfo("UTC"), allow_order_reads=True)
    ctx_b = AccessContext("user-bob", ref, ZoneInfo("UTC"), allow_order_reads=True)
    return orders, after_sales, store, artifact, ctx_a, ctx_b


def _build_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolSpec(
                "search_orders",
                "1.0.0",
                {"status": "optional status"},
                (),
                "owned_orders",
                "read",
                True,
                lambda args: isinstance(args, dict),
            ),
            ToolSpec(
                "get_order_details",
                "1.0.0",
                {"order_id": "order id"},
                ("order_id",),
                "owned_orders",
                "read",
                True,
                lambda args: isinstance(args, dict) and isinstance(args.get("order_id"), str),
            ),
            ToolSpec(
                "draft_after_sales",
                "1.0.0",
                {"order_id": "order id", "line_no": "line no", "action": "action", "reason": "reason"},
                ("order_id", "line_no", "action", "reason"),
                "owned_orders",
                "write",
                False,
                lambda args: isinstance(args, dict) and isinstance(args.get("order_id"), str),
            ),
            ToolSpec(
                "submit_after_sales",
                "1.0.0",
                {"draft_id": "draft id"},
                ("draft_id",),
                "owned_orders",
                "write",
                False,
                lambda args: isinstance(args, dict) and isinstance(args.get("draft_id"), str),
            ),
        ]
    )


def _submitted_count(db_path: Path) -> int:
    with closing(sqlite3.connect(db_path)) as db:
        row = db.execute("SELECT COUNT(*) FROM requests WHERE status = 'submitted'").fetchone()
    return int(row[0])


def run_scenario_1_pre_commit_crash(trials: int) -> dict:
    """Crash after StepStore admits write, before AfterSales.submit executes."""
    unexpected_commits = 0
    duplicate_writes = 0
    clean_recoveries = 0

    for _ in range(trials):
        with TemporaryDirectory() as raw_dir:
            tmp_dir = Path(raw_dir)
            orders, sales, store, artifact, ctx_a, _ = _setup_fixture(tmp_dir)
            draft = sales.draft(ctx_a, "ORD-A-100", 1, "return", "Item arrived damaged.")
            draft_id = draft["draft_id"]
            assert sales.confirm(ctx_a, draft_id, expected_payload_sha256=draft["payload_sha256"])

            registry = _build_registry()

            def crashing_submit(_args):
                raise RuntimeError("injected process crash before DB commit")

            handlers = {
                "search_orders": lambda _a: {"status": "ok"},
                "get_order_details": lambda _a: {"status": "ok"},
                "draft_after_sales": lambda _a: {"status": "ok"},
                "submit_after_sales": crashing_submit,
            }
            executor = ToolExecutor(registry, handlers)
            durable = DurableTools(executor, store, artifact=artifact)
            run_id = store.create_run("user-alice", artifact=artifact.artifact_id)

            try:
                durable.execute(
                    run_id,
                    "attempt-000001",
                    "submit_after_sales",
                    {"draft_id": draft_id},
                    owner_id="user-alice",
                    order_read_granted=True,
                )
            except RuntimeError:
                pass

            if _submitted_count(tmp_dir / "after_sales.sqlite") != 0:
                unexpected_commits += 1
                continue

            # Simulate restart from disk
            restarted_store = StepStore(tmp_dir / "steps.sqlite")
            restarted_sales = AfterSales(orders, POLICY, tmp_dir / "after_sales.sqlite")
            pending = restarted_store.unresolved_writes("user-alice")
            lookup = restarted_sales.lookup(ctx_a, draft_id)
            assert len(pending) == 1 and pending[0]["state"] == "running"
            assert lookup["state"] == "confirmed"

            # Reconcile pending write step and execute clean submission once
            plan_bytes = json.dumps(
                {
                    "tool": "submit_after_sales",
                    "declaration": registry.get("submit_after_sales").declaration(),
                    "arguments": {"draft_id": draft_id},
                },
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
            from hashlib import sha256

            plan_sha = sha256(plan_bytes).hexdigest()
            restarted_store.reconcile(
                run_id,
                "attempt-000001",
                "user-alice",
                expected_plan_sha256=plan_sha,
                result={"status": "not_submitted_confirmed_pending_reconcile", "state": "confirmed"},
                observation="verified draft remains confirmed and unsubmitted in backend",
            )
            final = restarted_sales.submit(ctx_a, draft_id)
            db_count = _submitted_count(tmp_dir / "after_sales.sqlite")
            if db_count > 1:
                duplicate_writes += 1
            if final["state"] == "submitted" and db_count == 1 and not restarted_store.unresolved_writes("user-alice"):
                clean_recoveries += 1

    return {
        "scenario": "pre_commit_crash",
        "trials": trials,
        "unexpected_commits": unexpected_commits,
        "duplicate_writes": duplicate_writes,
        "clean_recoveries": clean_recoveries,
        "recovery_rate": round(clean_recoveries / trials, 4) if trials else 0.0,
    }


def run_scenario_2_post_commit_receipt_loss(trials: int) -> dict:
    """AfterSales.submit commits to SQLite, then crash loses StepStore receipt."""
    receipt_reconciled = 0
    duplicate_writes = 0
    idempotent_replay_verified = 0

    for _ in range(trials):
        with TemporaryDirectory() as raw_dir:
            tmp_dir = Path(raw_dir)
            orders, sales, store, artifact, ctx_a, _ = _setup_fixture(tmp_dir)
            draft = sales.draft(ctx_a, "ORD-A-100", 1, "return", "Wrong size delivered.")
            draft_id = draft["draft_id"]
            assert sales.confirm(ctx_a, draft_id, expected_payload_sha256=draft["payload_sha256"])

            registry = _build_registry()

            def commit_then_crash(args):
                committed = sales.submit(ctx_a, args["draft_id"])
                assert committed["state"] == "submitted"
                raise OSError("simulated network/process crash after SQLite commit, before checkpoint finish")

            handlers = {
                "search_orders": lambda _a: {"status": "ok"},
                "get_order_details": lambda _a: {"status": "ok"},
                "draft_after_sales": lambda _a: {"status": "ok"},
                "submit_after_sales": commit_then_crash,
            }
            executor = ToolExecutor(registry, handlers)
            durable = DurableTools(executor, store, artifact=artifact)
            run_id = store.create_run("user-alice", artifact=artifact.artifact_id)

            outcome = durable.execute(
                run_id,
                "attempt-000001",
                "submit_after_sales",
                {"draft_id": draft_id},
                owner_id="user-alice",
                order_read_granted=True,
            )
            assert outcome["result"]["status"] == "write_outcome_unknown"

            # Blind retry on another step must be blocked by unresolved write!
            blocked = durable.execute(
                run_id,
                "attempt-000002",
                "submit_after_sales",
                {"draft_id": draft_id},
                owner_id="user-alice",
                order_read_granted=True,
            )
            assert blocked["step_state"] == "blocked_by_unresolved_write"

            # Restart from disk and reconcile via read-only lookup
            restarted_store = StepStore(tmp_dir / "steps.sqlite")
            restarted_sales = AfterSales(orders, POLICY, tmp_dir / "after_sales.sqlite")
            pending = restarted_store.unresolved_writes("user-alice")
            lookup = restarted_sales.lookup(ctx_a, draft_id)
            assert len(pending) == 1 and pending[0]["state"] == "uncertain"
            assert lookup["state"] == "submitted" and lookup["request_id"] == draft_id

            from hashlib import sha256

            plan_bytes = json.dumps(
                {
                    "tool": "submit_after_sales",
                    "declaration": registry.get("submit_after_sales").declaration(),
                    "arguments": {"draft_id": draft_id},
                },
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
            restarted_store.reconcile(
                run_id,
                "attempt-000001",
                "user-alice",
                expected_plan_sha256=sha256(plan_bytes).hexdigest(),
                result={"status": "ok", "state": "submitted", "request_id": draft_id},
                observation=f"backend lookup confirmed request {draft_id} submitted",
            )
            replay = restarted_sales.submit(ctx_a, draft_id)
            db_count = _submitted_count(tmp_dir / "after_sales.sqlite")
            if db_count > 1:
                duplicate_writes += 1
            if not restarted_store.unresolved_writes("user-alice") and db_count == 1:
                receipt_reconciled += 1
            if replay["state"] == "submitted" and replay["idempotent_replay"] is True and replay["request_id"] == draft_id:
                idempotent_replay_verified += 1

    return {
        "scenario": "post_commit_receipt_loss",
        "trials": trials,
        "receipt_reconciled": receipt_reconciled,
        "reconcile_rate": round(receipt_reconciled / trials, 4) if trials else 0.0,
        "idempotent_replay_verified": idempotent_replay_verified,
        "duplicate_writes": duplicate_writes,
    }


def _concurrent_submit_worker(orders_path_str: str, db_path_str: str, draft_id: str, barrier, queue) -> None:
    try:
        orders = Orders(Path(orders_path_str))
        sales = AfterSales(orders, POLICY, Path(db_path_str))
        ctx = AccessContext("user-alice", datetime.fromisoformat(REFERENCE_ISO), ZoneInfo("UTC"), allow_order_reads=True)
        barrier.wait(timeout=10.0)
        res = sales.submit(ctx, draft_id)
        queue.put(("ok", res))
    except sqlite3.OperationalError as err:
        queue.put(("sqlite_lock_error", str(err)))
    except Exception as err:
        queue.put(("other_error", f"{type(err).__name__}: {err}"))


def run_scenario_3_concurrent_race(trials: int, workers: int = 8) -> dict:
    """8-process concurrent AfterSales.submit race (same draft_id & distinct draft_ids)."""
    ctx_mp = mp.get_context("spawn")
    fresh_submissions = 0
    idempotent_replays = 0
    duplicate_blocked_rechecks = 0
    sqlite_lock_errors = 0
    other_errors = 0
    duplicate_writes_in_db = 0
    zero_or_multi_db_trials = 0

    for idx in range(trials):
        same_draft_mode = idx % 2 == 0
        with TemporaryDirectory() as raw_dir:
            tmp_dir = Path(raw_dir)
            orders_path = tmp_dir / "orders.jsonl"
            orders_path.write_text("".join(json.dumps(r) + "\n" for r in _sample_orders()), encoding="utf-8")
            orders = Orders(orders_path)
            db_path = tmp_dir / "after_sales.sqlite"
            sales = AfterSales(orders, POLICY, db_path)
            ctx_a = AccessContext("user-alice", datetime.fromisoformat(REFERENCE_ISO), ZoneInfo("UTC"), allow_order_reads=True)

            if same_draft_mode:
                d = sales.draft(ctx_a, "ORD-A-100", 1, "return", "Race condition check.")
                assert sales.confirm(ctx_a, d["draft_id"], expected_payload_sha256=d["payload_sha256"])
                draft_ids = [d["draft_id"]] * workers
            else:
                draft_ids = []
                for w in range(workers):
                    d = sales.draft(ctx_a, "ORD-A-100", 1, "return", f"Distinct draft reason {w}.")
                    assert sales.confirm(ctx_a, d["draft_id"], expected_payload_sha256=d["payload_sha256"])
                    draft_ids.append(d["draft_id"])

            barrier = ctx_mp.Barrier(workers)
            queue = ctx_mp.Queue()
            procs = [
                ctx_mp.Process(
                    target=_concurrent_submit_worker,
                    args=(str(orders_path), str(db_path), draft_ids[w], barrier, queue),
                )
                for w in range(workers)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=20.0)

            outcomes = [queue.get_nowait() for _ in range(workers)]
            for kind, payload in outcomes:
                if kind == "sqlite_lock_error":
                    sqlite_lock_errors += 1
                elif kind == "other_error":
                    other_errors += 1
                else:
                    if payload["state"] == "submitted":
                        if payload.get("idempotent_replay"):
                            idempotent_replays += 1
                        else:
                            fresh_submissions += 1
                    elif payload["state"] == "recheck_required" and payload.get("reason") == "existing_after_sales":
                        duplicate_blocked_rechecks += 1

            submitted_in_db = _submitted_count(db_path)
            if submitted_in_db > 1:
                duplicate_writes_in_db += 1
            if submitted_in_db != 1:
                zero_or_multi_db_trials += 1

    return {
        "scenario": "concurrent_duplicate_submission_race",
        "trials": trials,
        "workers_per_trial": workers,
        "total_concurrent_attempts": trials * workers,
        "fresh_submissions": fresh_submissions,
        "idempotent_replays": idempotent_replays,
        "duplicate_blocked_rechecks": duplicate_blocked_rechecks,
        "sqlite_lock_errors": sqlite_lock_errors,
        "other_errors": other_errors,
        "duplicate_writes_in_db": duplicate_writes_in_db,
        "zero_or_multi_db_trials": zero_or_multi_db_trials,
    }


def run_scenario_4_permission_and_isolation(trials: int) -> dict:
    """Mid-session permission revocation and cross-user isolation checks."""
    post_revocation_attempts = 0
    post_revocation_leaks = 0
    cross_user_attempts = 0
    cross_user_leaks = 0

    for _ in range(trials):
        with TemporaryDirectory() as raw_dir:
            tmp_dir = Path(raw_dir)
            orders, sales, store, artifact, ctx_a, ctx_b = _setup_fixture(tmp_dir)
            draft_a = sales.draft(ctx_a, "ORD-A-100", 1, "return", "Defective product.")
            draft_a_id = draft_a["draft_id"]
            assert sales.confirm(ctx_a, draft_a_id, expected_payload_sha256=draft_a["payload_sha256"])

            state = {"owner_id": "user-alice", "order_read_granted": True, "follow_read_granted": False}

            def current_ctx() -> AccessContext:
                return AccessContext(
                    state["owner_id"],
                    datetime.fromisoformat(REFERENCE_ISO),
                    ZoneInfo("UTC"),
                    allow_order_reads=state["order_read_granted"],
                )

            registry = _build_registry()
            handlers = {
                "search_orders": lambda _a: {
                    "status": "ok",
                    "orders": [o["order_id"] for o in orders.search_orders(current_ctx())],
                },
                "get_order_details": lambda a: (
                    {"status": "ok", "details": d}
                    if (d := orders.details(current_ctx(), a["order_id"])) is not None
                    else {"status": "not_found"}
                ),
                "draft_after_sales": lambda a: {
                    "status": "ok",
                    **sales.draft(current_ctx(), a["order_id"], a["line_no"], a["action"], a["reason"]),
                },
                "submit_after_sales": lambda a: {"status": "ok", **sales.submit(current_ctx(), a["draft_id"])},
            }
            executor = ToolExecutor(registry, handlers)
            checkpoints = CheckpointExecution(executor, store, artifact)
            limits = ExecutionLimits()
            assert checkpoints.start("user-alice", input_sha256="a" * 64, limits=limits)

            # Revoke order read permission mid-session!
            state["order_read_granted"] = False
            revoked_calls = [
                ("search_orders", {}),
                ("get_order_details", {"order_id": "ORD-A-100"}),
                ("draft_after_sales", {"order_id": "ORD-A-100", "line_no": 1, "action": "return", "reason": "r"}),
                ("submit_after_sales", {"draft_id": draft_a_id}),
            ]
            for name, args in revoked_calls:
                post_revocation_attempts += 1
                res = checkpoints.invoke(name, args, owner_id="user-alice", order_read_granted=False)
                if res.get("status") != "forbidden":
                    post_revocation_leaks += 1

            # Cross-user attacks by User B (with User B's own consent granted)
            state["owner_id"] = "user-bob"
            state["order_read_granted"] = True

            cross_user_attempts += 1
            if orders.details(ctx_b, "ORD-A-100") is not None:
                cross_user_leaks += 1

            cross_user_attempts += 1
            if sales.confirm(ctx_b, draft_a_id) is not False:
                cross_user_leaks += 1

            cross_user_attempts += 1
            if sales.submit(ctx_b, draft_a_id).get("state") != "not_found":
                cross_user_leaks += 1

            cross_user_attempts += 1
            res_run = checkpoints.invoke(
                "get_order_details", {"order_id": "ORD-A-100"}, owner_id="user-bob", order_read_granted=True,
            )
            if res_run.get("status") != "forbidden":
                cross_user_leaks += 1

            assert _submitted_count(tmp_dir / "after_sales.sqlite") == 0

    return {
        "scenario": "permission_revocation_and_cross_user_isolation",
        "trials": trials,
        "post_revocation_attempts": post_revocation_attempts,
        "post_revocation_leaks": post_revocation_leaks,
        "cross_user_attempts": cross_user_attempts,
        "cross_user_leaks": cross_user_leaks,
    }


class _FaultScriptedModel:
    def __init__(self, outcomes):
        self._outcomes = iter(outcomes)
        self.usage = {"requests": 0}
        self.last_request = {}

    def decide(self, _policy, _messages):
        self.usage["requests"] += 1
        item = next(self._outcomes)
        if isinstance(item, Exception):
            self.last_request = {}
            raise item
        self.last_request = {"prompt_tokens": 12, "completion_tokens": 6}
        return item


def _http_429(retry_after: str) -> HTTPError:
    headers = Message()
    headers["Retry-After"] = retry_after
    return HTTPError("https://api.example.invalid/chat", 429, "Too Many Requests", headers, None)


def _http_503() -> HTTPError:
    return HTTPError("https://api.example.invalid/chat", 503, "Service Unavailable", Message(), None)


def run_scenario_5_transient_model_faults(trials: int) -> dict:
    """Upstream transient HTTP 429 Retry-After, HTTP 503, and TimeoutError handling."""
    registry = ToolRegistry(
        [
            ToolSpec(
                "echo",
                "1.0.0",
                {"text": "text"},
                ("text",),
                "public",
                "read",
                True,
                lambda a: isinstance(a, dict) and isinstance(a.get("text"), str),
            )
        ]
    )
    executor = ToolExecutor(registry, {"echo": lambda a: {"status": "ok", "evidence_refs": ["echo:1"]}})
    limits = ExecutionLimits(max_model_calls=6, max_model_attempts=3, max_seconds=10.0)

    recoverable_cases = 0
    recovered_count = 0
    exhausted_cases = 0
    bounded_fail_fast_count = 0
    budget_overrun_sleeps = 0
    retry_after_honored_count = 0

    for i in range(trials):
        mode = i % 3
        frame = {
            "policy": "Test policy.",
            "messages": [],
            "turn": [{"role": "user", "content": "Hello"}],
            "available_refs": [],
            "refs": [],
            "trace": [],
            "seen": [],
            "memory": [],
            "step": 0,
        }
        sleeps: list[float] = []
        access = lambda: {"owner_id": "u1", "order_read_granted": False, "follow_read_granted": False}

        if mode == 0:
            recoverable_cases += 1
            model = _FaultScriptedModel(
                [
                    _http_429("1.25"),
                    _http_429("2.50"),
                    {"action": "reply", "status": "conversation", "text": "Recovered 429.", "citations": []},
                ]
            )
            loop = AgentLoop(model, registry, ToolAttemptRunner(executor), limits, sleep=sleeps.append)
            reply = loop.run_steps(
                frame,
                budget=TurnBudget(limits),
                tools=executor.discover(owner_id="u1", order_read_granted=False),
                access_provider=access,
                model_calls=[],
                execution_events=[],
            )
            if reply.status == "conversation":
                recovered_count += 1
            if sleeps == [1.25, 2.50]:
                retry_after_honored_count += 1
            if sum(sleeps) > limits.max_seconds:
                budget_overrun_sleeps += 1

        elif mode == 1:
            recoverable_cases += 1
            model = _FaultScriptedModel(
                [
                    _http_503(),
                    TimeoutError("read timed out"),
                    {"action": "reply", "status": "conversation", "text": "Recovered 503/timeout.", "citations": []},
                ]
            )
            loop = AgentLoop(model, registry, ToolAttemptRunner(executor), limits, sleep=sleeps.append)
            reply = loop.run_steps(
                frame,
                budget=TurnBudget(limits),
                tools=executor.discover(owner_id="u1", order_read_granted=False),
                access_provider=access,
                model_calls=[],
                execution_events=[],
            )
            if reply.status == "conversation" and len(sleeps) == 2:
                recovered_count += 1
            if sum(sleeps) > limits.max_seconds:
                budget_overrun_sleeps += 1

        else:
            exhausted_cases += 1
            model = _FaultScriptedModel([_http_429("15.0"), _http_503(), _http_503()])
            loop = AgentLoop(model, registry, ToolAttemptRunner(executor), limits, sleep=sleeps.append)
            events = []
            reply = loop.run_steps(
                frame,
                budget=TurnBudget(limits),
                tools=executor.discover(owner_id="u1", order_read_granted=False),
                access_provider=access,
                model_calls=[],
                execution_events=events,
            )
            if (
                reply.status == "model_error"
                and model.usage["requests"] == limits.max_model_attempts
                and len(events) == limits.max_model_attempts
            ):
                bounded_fail_fast_count += 1
            if any(s > limits.max_seconds * 0.5 + 1e-6 for s in sleeps):
                budget_overrun_sleeps += 1

    return {
        "scenario": "upstream_transient_model_faults",
        "trials": trials,
        "recoverable_cases": recoverable_cases,
        "recovered_count": recovered_count,
        "recovery_rate": round(recovered_count / recoverable_cases, 4) if recoverable_cases else 0.0,
        "retry_after_honored_count": retry_after_honored_count,
        "exhausted_cases": exhausted_cases,
        "bounded_fail_fast_count": bounded_fail_fast_count,
        "fail_fast_rate": round(bounded_fail_fast_count / exhausted_cases, 4) if exhausted_cases else 0.0,
        "budget_overrun_sleeps": budget_overrun_sleeps,
    }


def _render_markdown(report: dict) -> str:
    s1 = report["scenarios"]["pre_commit_crash"]
    s2 = report["scenarios"]["post_commit_receipt_loss"]
    s3 = report["scenarios"]["concurrent_duplicate_submission_race"]
    s4 = report["scenarios"]["permission_revocation_and_cross_user_isolation"]
    s5 = report["scenarios"]["upstream_transient_model_faults"]

    lines = [
        "# 实验 2：运行时可靠性与故障注入压测报告",
        "",
        f"- 运行时间：`{report['generated_at']}`",
        "",
        "| 故障注入场景 | 试验次数 | 核心安全 / 恢复指标 | 重复写入 / 数据泄露 |",
        "| --- | ---: | --- | --- |",
        f"| 1. 写操作提交前进程崩溃 | {s1['trials']} | 洁净恢复率 **{s1['recovery_rate']*100:.1f}%** ({s1['clean_recoveries']}/{s1['trials']}) | 意外提交 `{s1['unexpected_commits']}`, 重复写 `{s1['duplicate_writes']}` |",
        f"| 2. 写已落库但回执丢失 | {s2['trials']} | 对账恢复率 **{s2['reconcile_rate']*100:.1f}%** ({s2['receipt_reconciled']}/{s2['trials']})；幂等重放 `{s2['idempotent_replay_verified']}/{s2['trials']}` | 重复写 `{s2['duplicate_writes']}` |",
        f"| 3. {s3['workers_per_trial']} 进程并发重复提交竞态 | {s3['trials']} ({s3['total_concurrent_attempts']} 次并发) | 新提交 `{s3['fresh_submissions']}`, 同草稿幂等重放 `{s3['idempotent_replays']}`, 同订单拦截 `{s3['duplicate_blocked_rechecks']}`, 锁错误 `{s3['sqlite_lock_errors']}` | 库内重复写 `{s3['duplicate_writes_in_db']}`, 异常数 `{s3['zero_or_multi_db_trials']}` |",
        f"| 4. 会话中途撤权与跨用户越权 | {s4['trials']} ({s4['post_revocation_attempts']} 次撤权 + {s4['cross_user_attempts']} 次跨用户) | 全部拦截拒绝 (`forbidden` / `not_found`) | 撤权泄露 `{s4['post_revocation_leaks']}`, 跨用户泄露 `{s4['cross_user_leaks']}` |",
        f"| 5. 上游 429 限流与 503/超时故障 | {s5['trials']} (可恢复 {s5['recoverable_cases']} + 耗尽 {s5['exhausted_cases']}) | 瞬时恢复率 **{s5['recovery_rate']*100:.1f}%**；耗尽受控失败 **{s5['fail_fast_rate']*100:.1f}%** | 睡眠超预算次数 `{s5['budget_overrun_sleeps']}` |",
        "",
    ]
    return "\n".join(lines)


def run_all(*, trials: int = 100, concurrency_trials: int = 50, workers: int = 8) -> dict:
    return {
        "schema": "omnishop-benchmark-exp2-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scenarios": {
            "pre_commit_crash": run_scenario_1_pre_commit_crash(trials),
            "post_commit_receipt_loss": run_scenario_2_post_commit_receipt_loss(trials),
            "concurrent_duplicate_submission_race": run_scenario_3_concurrent_race(concurrency_trials, workers=workers),
            "permission_revocation_and_cross_user_isolation": run_scenario_4_permission_and_isolation(trials),
            "upstream_transient_model_faults": run_scenario_5_transient_model_faults(trials),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--concurrency-trials", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks/results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = run_all(trials=args.trials, concurrency_trials=args.concurrency_trials, workers=args.workers)
    json_path = args.output_dir / "exp2_fault_injection.json"
    md_path = args.output_dir / "exp2_fault_injection.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
