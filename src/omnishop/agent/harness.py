"""Bounded model-directed tool execution with trusted account isolation."""

from dataclasses import asdict
from datetime import date
from functools import partial
from hashlib import sha256
from itertools import chain
import json
import re
import sqlite3
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from omnishop.agent.tool_specs import TOOL_CONTRACTS, TOOL_REGISTRY, valid_args
from omnishop.runtime import agent_loop as loop_protocol, env as env_protocol, tool_registry as registry_protocol
from omnishop.agent.knowledge import DEFAULT_GUIDES, search_buying_knowledge, knowledge_inventory, validate_open_query_policy
from omnishop.agent.run_records import run_record, value_hash
from omnishop.runtime.agent_loop import AgentLoop, LoopHooks, Reply, STATUSES, default_validate_reply, tool_message
from omnishop.runtime.execution import ExecutionLimits, TurnBudget, LimitExceeded
from omnishop.runtime.tool_runner import ToolAttemptRunner
from omnishop.runtime import execution as budget_protocol, tool_runner as runner_protocol
from omnishop.runtime.artifacts import ArtifactMismatch, VerifiedArtifact
from omnishop.runtime.checkpoint_execution import CheckpointAdmissionError, CheckpointExecution, RunCancelled
from omnishop.runtime.step_store import StepConflict
from omnishop.runtime import artifacts as artifact_protocol, checkpoint_execution as checkpoint_protocol
from omnishop.runtime import durable_tools as durable_protocol, step_store as step_protocol
from omnishop.agent.runtime_binding import fingerprint, runtime_binding, verify_runtime
from omnishop.agent.preferences import validate_domain
from omnishop.runtime.context import ContextTooLarge, select_history
from omnishop.runtime import context as context_protocol
from omnishop.agent.model import (FINAL_REPLY_CONTEXT_VERSION, POLICY, RUNTIME_CONTEXT_HEADER, DecisionModel,
                                  GLMDecisionModel, final_reply_request, policy_for_tools)
from omnishop.agent.tools import AccessContext, OrderDataUnavailable, resolve_order_period
from omnishop.agent.shopping_tools import ShoppingTools, after_sales_tool_view, product_refs
from omnishop.agent.catalog_context import PROJECTION_VERSION, project_catalog_context
from omnishop.agent.catalog_tasks import (TASK_OBSERVATION, catalog_hard_conditions, continue_catalog_task,
                                          exposed_catalog_tasks, update_catalog_tasks)
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime import tool_executor as executor_protocol


MAX_TOOL_CALLS = 5
HISTORY_TURNS = 6
PRIVATE_TOOLS = frozenset(name for name, spec in TOOL_REGISTRY.specs.items() if spec.access_scope == 'owned_orders')


def private_history(turn):
    return (turn.get('contains_private_context') is True
            or any(ref.startswith(('order:', 'orders:', 'after_sales:')) for ref in turn.get('refs', []))
            or any(message.get('role') == 'tool' and message.get('name') in PRIVATE_TOOLS
                   for message in turn.get('messages', [])))


def private_follow_history(turn):
    return (turn.get('contains_follow_context') is True
            or any(ref.startswith('follows:') for ref in turn.get('refs', []))
            or any(message.get('role') == 'tool' and message.get('name') == 'list_followed_store_arrivals'
                   for message in turn.get('messages', [])))
ORDER_STATUSES = {"placed", "shipped", "delivered", "cancelled"}



def prepare_catalog_search(arguments, active_tasks, *, continued_task=None, revised=()):
    effective = dict(arguments)
    task = effective.pop("search_task", None)
    # A single-target search cannot escape its guard by adding a slug only on retry.
    if continued_task is not None:
        task = continued_task
    elif None in active_tasks:
        task = None
    elif task is None and active_tasks:
        if len(active_tasks) > 1:
            raise ValueError("Specify the original search_task for this retry")
        task = next(iter(active_tasks))
    declared = catalog_hard_conditions(effective)
    previous = catalog_hard_conditions(active_tasks.get(task, {}))
    # Budget amount and inclusivity are a single condition. The first accepted
    # value holds for this task and turn, including on no_match retries.
    changed = {key: value for key, value in previous.items() if key not in revised and declared.get(key) != value}
    effective.update(changed)
    if "budget_minor" in effective:
        effective.setdefault("budget_inclusive", False)
    else:
        effective.pop("budget_inclusive", None)
    return task, effective, changed



def remembered_result(name, result):
    if result['status'] == 'write_outcome_unknown':
        return result
    if name == 'search_catalog' and result['status'] == 'no_match' and 'catalog_task' in result:
        return {key: result[key] for key in ('status', 'data', 'evidence_refs', 'search_conditions', 'catalog_task')}
    if result["status"] != "ok":
        return None
    if name == "search_orders":
        return result
    if name == "analyze_orders":
        return result
    if name == 'get_order_details':
        return result
    if name == "search_buying_knowledge":
        return result
    if name == 'get_price_history':
        return result
    if name in {'read_product_field', 'get_product_evidence', 'list_store_arrivals', 'list_followed_store_arrivals'}:
        return result
    if name in {"check_after_sales", "draft_after_sales", "submit_after_sales", 'get_after_sales_request', 'list_after_sales_requests'}:
        return result
    cards = [{key: value for key, value in row.items() if key != "evidence"} for row in result["data"]]
    refs = [ref for ref in result["evidence_refs"] if ref.endswith((":title", ":price", ':price_status:missing',
                                                                   ':price_status:invalid', ':average_rating', ':rating_number'))]
    summary = {"status": "ok", "data": cards, "evidence_refs": refs}
    if "search_conditions" in result:
        summary["search_conditions"] = result["search_conditions"]
    if "catalog_task" in result:
        summary["catalog_task"] = result["catalog_task"]
    if name == 'get_products' and 'price_comparison' in result:
        summary['price_comparison'] = result['price_comparison']
    return summary


def observed_after_sales_receipts(events):
    receipts = {}
    for event in events:
        if event['kind'] != 'tool' or event['trace']['tool'] not in {'draft_after_sales', 'submit_after_sales'}:
            continue
        result = event['result']
        data = result.get('data')
        if result['status'] != 'ok' or not isinstance(data, dict) or data.get('simulation') is not True:
            continue
        state = data.get('state')
        if event['trace']['tool'] == 'submit_after_sales' and state == 'submitted':
            identifier = data.get('request_id')
            comparison = data.get('price_comparison', {})
        elif event['trace']['tool'] == 'draft_after_sales' and state == 'draft':
            identifier = data.get('draft_id')
            draft = data.get('draft')
            comparison = draft.get('price_comparison', {}) if isinstance(draft, dict) else {}
        else:
            continue
        if not isinstance(identifier, str) or not identifier:
            continue
        receipt = {'request_id': identifier, 'state': state, 'simulation': True}
        if isinstance(comparison, dict) and type(comparison.get('difference_minor')) is int:
            receipt['difference_minor'] = comparison['difference_minor']
        receipts[identifier] = receipt
    return list(receipts.values())


class Agent:
    def __init__(self, catalog, orders, access: AccessContext, model: DecisionModel | None = None, *, after_sales=None, run_records=None,
                 limits=None, clock=None, checkpoint_store=None, checkpoint_artifact=None,
                 preference_store=None, preference_domain=None, allow_writes=True, knowledge_path=None,
                 knowledge_review_date=None, knowledge_open_query_policy=None,
                 resumable_turns=False, price_history=None, store_arrivals=None):
        self.catalog = catalog
        self.orders = orders
        self._access = access
        self.model = model
        if (checkpoint_store is None) != (checkpoint_artifact is None):
            raise ValueError('Checkpoint store and verified artifact must be configured together')
        if checkpoint_store is not None and (not isinstance(checkpoint_artifact, VerifiedArtifact)
                                            or not isinstance(access.user_id, str) or not access.user_id.strip()):
            raise ValueError('Checkpoint execution requires a verified artifact and a trusted owner')
        self.checkpoint_store, self.checkpoint_artifact = checkpoint_store, checkpoint_artifact
        if resumable_turns and (checkpoint_store is None or preference_store is not None or clock is not None):
            raise ValueError('Resumable turns require checkpoints, the host clock, and no saved preference store')
        self.resumable_turns = resumable_turns
        if (preference_store is None) != (preference_domain is None):
            raise ValueError('A preference store and selected catalog domain are required together')
        if preference_store is not None:
            if not isinstance(access.user_id, str) or not access.user_id.strip():
                raise ValueError('Preference use requires an explicit trusted account')
            if validate_domain(preference_domain) not in catalog.paths:
                raise ValueError('Preference scope must be a loaded catalog domain')
        self.preference_store, self.preference_domain = preference_store, preference_domain
        self._preference_owner = access.user_id
        self._used_preference_revision = None
        self._preference_context_status = None
        self.after_sales = after_sales
        self.price_history = price_history
        self.store_arrivals = store_arrivals
        self.knowledge_path = Path(knowledge_path) if knowledge_path is not None else None
        if knowledge_review_date is not None and type(knowledge_review_date) is not date:
            raise ValueError('The knowledge review date must be a calendar date')
        self.knowledge_review_date = knowledge_review_date
        self.knowledge_open_query_policy = validate_open_query_policy(knowledge_open_query_policy)
        self._turn_knowledge_review_date = None
        self.tool_executor = ToolExecutor(TOOL_REGISTRY, {
            name: (lambda args, name=name: self._shopping_tools().execute(name, args))
            for name in TOOL_REGISTRY.specs}, allow_writes=allow_writes)
        self.tool_runner = ToolAttemptRunner(self.tool_executor)
        self.run_records = run_records
        self.session_id = uuid4().hex
        self.last_run_id = None
        self.model_calls = []
        self.history = []
        self._history_identity = access.user_id
        self.limits, self.clock = limits or ExecutionLimits(), clock
        self._budget = None
        self.execution_events = []
        self.effective_policy = None
        self.initial_messages = []
        self._accepted_turn_for_run = None
        self._context_selection = None
        self._pending_write_count = 0
        self._waiting_draft_count = 0
        self._approved_draft = None
        self._turn_lock = Lock()

    @property
    def access(self):
        return self._access

    def _tool_access(self):
        return {'owner_id': self.access.user_id, 'order_read_granted': self.access.allow_order_reads,
                'follow_read_granted': self.access.allow_follow_reads}

    def _remember_turn(self, messages, refs, *, asked_clarification=False):
        accepted = {"messages": messages, "refs": refs}
        if asked_clarification:
            accepted['asked_clarification'] = True
        # Derived replies and later recommendations can repeat private facts even
        # after the original tool result falls outside the history window.
        accepted['contains_private_context'] = (self._pending_write_count > 0 or self._waiting_draft_count > 0 or private_history(accepted)
                                               or any(private_history(turn) for turn in self.history))
        if private_follow_history(accepted) or any(private_follow_history(turn) for turn in self.history):
            accepted['contains_follow_context'] = True
        accepted['history_owner_hash'] = value_hash(self.access.user_id)
        revision = self._used_preference_revision or next(
            (turn['preference_revision'] for turn in reversed(self.history) if 'preference_revision' in turn), None)
        if revision is not None:
            accepted['preference_revision'] = revision
        catalog_tasks = update_catalog_tasks(self._catalog_tasks(), messages)
        if catalog_tasks:
            accepted['catalog_tasks'] = catalog_tasks
        self.history.append(accepted)
        self._accepted_turn_for_run = accepted
        self.history = self.history[-HISTORY_TURNS:]

    @property
    def session_state(self):
        self._guard_history_access()
        state = {"recent_products": [], "recent_order_ids": [], "drafts": [], "search_conditions": [],
                 "catalog_tasks": self._catalog_tasks()}
        for turn in self.history:
            for message in turn["messages"]:
                if message["role"] != "tool":
                    continue
                result = json.loads(message["content"])
                name, data = message["name"], result["data"]
                if "search_conditions" in result:
                    state["search_conditions"].append(result["search_conditions"])
                if name in {"get_products", "search_catalog", "get_product_evidence", "read_product_field", "verify_product_requirements"}:
                    state["recent_products"].extend({"product_id": row["product_id"], "title": row["title"]} for row in data)
                if name == "search_orders":
                    state["recent_order_ids"].extend(row["order_id"] for row in data)
                if name == "draft_after_sales" and data.get("draft_id"):
                    state["drafts"].append({"draft_id": data["draft_id"], "state_at_creation": data["state"]})
        return {key: values[-20:] for key, values in state.items()}

    def _catalog_tasks(self):
        return self.history[-1].get('catalog_tasks', []) if self.history else []

    def _guard_history_access(self):
        current = self.access.user_id
        current_hash = value_hash(current)
        identity_changed = self._history_identity != current or any(
            turn.get('history_owner_hash', current_hash) != current_hash for turn in self.history)
        revoked = not TOOL_REGISTRY.get('search_orders').allows(owner_id=current,
                    order_read_granted=self.access.allow_order_reads) and any(
            private_history(turn) for turn in self.history)
        revoked = revoked or (not TOOL_REGISTRY.get('list_followed_store_arrivals').allows(**self._tool_access())
                              and any(private_follow_history(turn) for turn in self.history))
        reason = 'history_identity_changed' if identity_changed else 'private_history_permission_revoked' if revoked else None
        self._history_identity = current
        if reason:
            # Drop the whole dependent context, not just tool-role messages:
            # assistant/user follow-ups may quote private observations.
            self.history = []
        return reason

    def run_turn(self, message):
        with self._turn_lock:
            return self._run_serial_turn(message)

    def resume_turn(self, run_id):
        if not self.resumable_turns:
            raise ValueError('Resumable checkpoint content is not enabled')
        with self._turn_lock:
            return self._run_serial_turn(None, resume_id=run_id)

    def _resume_binding(self, checkpoints):
        return {'order_reads': self.access.allow_order_reads is True,
                **({'follow_reads': self.access.allow_follow_reads is True} if self.store_arrivals is not None else {}),
                'backend': checkpoints.recovery_bindings}

    def _observe_confirmation(self, request, *, allow_submitted):
        if self.after_sales is None or not self.tool_executor.allow_writes:
            return None
        observed = self.after_sales.lookup(self.access, request['draft_id'])
        valid = observed.get('confirmation_valid') is True
        if ((valid or allow_submitted and observed.get('state') == 'submitted') and observed.get('simulation') is True
                and observed.get('request_id') == request['draft_id']
                and observed.get('payload_sha256') == request['payload_sha256']):
            return {key: observed[key] for key in ('request_id', 'payload_sha256', 'confirmed_at',
                    'confirmation_expires_at', 'simulation', 'evidence_refs', 'state')} | {'submission_allowed': valid}
        return None

    def _forget_stale_preference_history(self, revision):
        retained = []
        changed = False
        for turn in self.history:
            dependency = turn.get('preference_revision')
            if dependency is None or dependency == revision:
                retained.append(turn)
                continue
            changed = True
            # Preserve only the structured outcome of an already attempted
            # write. Its original message and assistant text may expose a
            # revoked preference or cause the model to apply it again.
            uncertain = []
            for message in turn['messages']:
                name = message.get('name')
                if message.get('role') != 'tool' or name not in {'draft_after_sales', 'submit_after_sales'}:
                    continue
                result = json.loads(message['content'])
                if result.get('status') == 'write_outcome_unknown':
                    data = {'state': 'unknown'}
                    draft_id = (result.get('data') or {}).get('draft_id')
                    if isinstance(draft_id, str) and re.fullmatch(r'[a-f0-9]{64}', draft_id):
                        data['draft_id'] = draft_id
                    uncertain.append(tool_message(name, {'status': 'write_outcome_unknown',
                                                         'data': data, 'evidence_refs': []}))
            if uncertain:
                retained.append({'messages': uncertain, 'refs': set(), 'contains_private_context': True,
                                 'history_owner_hash': value_hash(self.access.user_id)})
        if changed:
            self.history = retained
        return changed

    def _run_serial_turn(self, message, *, resume_id=None):
        started = monotonic()
        self.model_calls = []
        self.execution_events, self.effective_policy, self.initial_messages = [], None, []
        self._accepted_turn_for_run = None
        self._context_selection = None
        self._pending_write_count = 0
        self._waiting_draft_count = 0
        self._used_preference_revision = self._preference_context_status = None
        self._turn_knowledge_review_date = self.knowledge_review_date or date.today()
        history_reset = self._guard_history_access()
        self._history_reset_reason = history_reset
        self._budget = TurnBudget(self.limits, self.clock)
        checkpoints = None
        resumed = False
        try:
            if self.checkpoint_store is not None:
                try:
                    self.checkpoint_artifact.check(TOOL_REGISTRY)
                    verify_runtime(self.checkpoint_artifact, runtime_binding(
                        root=self.checkpoint_artifact.root, model=self.model, catalog=self.catalog, orders=self.orders,
                        after_sales=self.after_sales, access=self.access, limits=self.limits, policy=POLICY,
                        preference_domain=self.preference_domain, knowledge_path=self.knowledge_path,
                        knowledge_review_date=self.knowledge_review_date,
                        knowledge_open_query_policy=self.knowledge_open_query_policy,
                        allow_writes=self.tool_executor.allow_writes, price_history=self.price_history,
                        store_arrivals=self.store_arrivals))
                except (ArtifactMismatch, OSError, ValueError):
                    reply = Reply('runtime_unavailable', diagnostics={'reason': 'checkpoint_artifact_mismatch'})
                else:
                    recovery = ({'after_sales_database_path_sha256': fingerprint(str(Path(self.after_sales.database).resolve()))}
                                if self.after_sales is not None and hasattr(self.after_sales, 'database') else {})
                    checkpoints = CheckpointExecution(self.tool_executor, self.checkpoint_store, self.checkpoint_artifact,
                                                      recovery_bindings=recovery)
                    self.tool_runner = ToolAttemptRunner(checkpoints)
                    if resume_id is None:
                        reply = self._run_turn(message, checkpoints=checkpoints)
                    else:
                        state = checkpoints.resume(resume_id, self.access.user_id, self._resume_binding(checkpoints),
                                                   observe_confirmation=self._observe_confirmation)
                        resumed = True
                        frame = state['frame']
                        if 'knowledge_review_date' in frame:
                            saved_review_date = date.fromisoformat(frame['knowledge_review_date'])
                            if self.knowledge_review_date is not None and saved_review_date != self.knowledge_review_date:
                                raise StepConflict('Checkpoint knowledge review date differs from the artifact')
                            self._turn_knowledge_review_date = saved_review_date
                        message = frame['turn'][0]['content']
                        self.history = [entry | {'refs': set(entry['refs'])} for entry in frame['history']]
                        self.effective_policy = frame['policy']
                        self.initial_messages = frame['initial_messages']
                        self.execution_events = frame['execution_events']
                        self.model_calls = frame['model_calls']
                        self._waiting_draft_count = frame['waiting_draft_count']
                        self._budget.started = self._budget.clock() - (self.limits.max_seconds - state['remaining_seconds'])
                        self._budget.model_calls = state['accounting']['admitted_attempts']
                        self._budget.reported_tokens = state['accounting']['reported_tokens_lower_bound']
                        self._budget.missing_usage_calls = state['accounting']['completed_attempts_with_missing_usage']
                        self._budget.tool_calls = max(state['step_count'], frame['tool_calls'])
                        self._approved_draft = state['confirmation']
                        if self._approved_draft is not None:
                            observation = tool_message('host_after_sales_confirmation', {
                                'status': 'ok', 'data': after_sales_tool_view(self._approved_draft),
                                'evidence_refs': self._approved_draft['evidence_refs'],
                            })
                            if observation not in frame['turn']:
                                frame['turn'].append(observation)
                                self.execution_events.append({'kind': 'host_observation', 'message': observation})
                            frame['refs'] = sorted(set(frame['refs']) | set(self._approved_draft['evidence_refs']))
                        reply = self._continue_turn(frame, checkpoints)
            else:
                reply = self._run_turn(message)
            if checkpoints is not None:
                reply.diagnostics['checkpoint'] = checkpoints.summary()
                reply.diagnostics['checkpoint']['pending_write_context_count'] = self._pending_write_count
                if resumed:
                    reply.diagnostics['checkpoint']['resumed'] = True
            if self._context_selection is not None:
                selected = self._context_selection
                reply.diagnostics['context'] = {'omitted_accepted_turns': selected.omitted_turns,
                    'retained_accepted_turns': selected.retained_turns, 'initial_request_bytes': selected.request_bytes,
                    'scope': 'initial_history_admission_current_turn_is_not_truncated'}
            if self._waiting_draft_count:
                reply.diagnostics['after_sales_waits'] = {'total_pending_drafts': self._waiting_draft_count,
                    'scope': 'simulated_backend_drafts_not_resumed_model_tasks'}
            if self._history_reset_reason:
                reply.diagnostics['history_reset_reason'] = self._history_reset_reason
            if self._preference_context_status:
                reply.diagnostics['preference_context'] = self._preference_context_status
            if receipts := observed_after_sales_receipts(self.execution_events):
                reply.diagnostics['after_sales_receipts'] = receipts
            reply.diagnostics['budget'] = self._budget.summary()
            if checkpoints is not None and checkpoints.run_id is not None and reply.status != 'waiting_confirmation':
                receipt_state, stored = checkpoints.finish_turn(asdict(reply))
                if stored['status'] == 'cancelled' and reply.status != 'cancelled':
                    # Cancellation beat the receipt transaction after the
                    # model returned. Keep the same history as a cancelled loop.
                    self._keep_only_attempted_writes()
                    reply = Reply(**stored)
                reply.diagnostics['checkpoint']['turn_receipt'] = receipt_state
        finally:
            self.tool_runner = ToolAttemptRunner(self.tool_executor)
            self._budget = None
            self._approved_draft = None
            self._turn_knowledge_review_date = None
        if self.run_records is not None and reply.status != 'waiting_confirmation':
            try:
                record_owner = getattr(self.run_records, 'owner_hash', None)
                if record_owner is not None and record_owner != value_hash(self.access.user_id):
                    raise ValueError('Run recorder belongs to a different account')
                record = run_record(message, reply, self.session_state, self.model_calls, POLICY, monotonic() - started)
                record["tool_contracts"] = {name: spec.declaration() for name, spec in TOOL_REGISTRY.specs.items()}
                record["reference_at"] = self.access.reference_at.isoformat()
                record["timezone"] = str(self.access.timezone)
                accepted = None
                if self._accepted_turn_for_run is not None:
                    accepted = {'messages': self._accepted_turn_for_run['messages'],
                                'refs': sorted(self._accepted_turn_for_run.get('refs', [])),
                                'contains_private_context': self._accepted_turn_for_run['contains_private_context'],
                                'history_owner_hash': self._accepted_turn_for_run['history_owner_hash']}
                    if 'preference_revision' in self._accepted_turn_for_run:
                        accepted['preference_revision'] = self._accepted_turn_for_run['preference_revision']
                    if self._accepted_turn_for_run.get('contains_follow_context'):
                        accepted['contains_follow_context'] = True
                    if 'catalog_tasks' in self._accepted_turn_for_run:
                        accepted['catalog_tasks'] = self._accepted_turn_for_run['catalog_tasks']
                    if self._accepted_turn_for_run.get('asked_clarification'):
                        accepted['asked_clarification'] = True
                record.update(effective_policy=self.effective_policy, initial_messages=self.initial_messages,
                              execution_events=self.execution_events, execution_limits=self.limits.__dict__,
                              accepted_turn=accepted, accepted_turn_recorded=accepted is not None)
                runtime_sources = [Path(__file__), *(Path(__file__).with_name(name) for name in
                                   ('model.py', 'tools.py', 'tool_specs.py', 'shopping_tools.py', 'runtime_binding.py', 'execution.py', 'run_records.py', 'after_sales.py', 'price_history.py', 'store_arrivals.py', 'evidence.py', 'evidence_selection.py', 'catalog_context.py', 'catalog_tasks.py', 'preferences.py')),
                                   Path(registry_protocol.__file__), Path(executor_protocol.__file__),
                                   Path(budget_protocol.__file__), Path(runner_protocol.__file__),
                                   Path(loop_protocol.__file__), Path(env_protocol.__file__),
                                   Path(artifact_protocol.__file__), Path(checkpoint_protocol.__file__),
                                   Path(durable_protocol.__file__), Path(step_protocol.__file__), Path(context_protocol.__file__)]
                record_fingerprint = lambda value: sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                record['runtime_fingerprints'] = {
                    'source_sha256': {(str(path.relative_to(Path(__file__).parents[1])) if path.parent != Path(__file__).parent else path.name):
                                      sha256(path.read_bytes()).hexdigest() for path in runtime_sources},
                    'vector_manifest_sha256': record_fingerprint(getattr(getattr(self.catalog, 'vector_index', None), 'manifest', None)),
                    'bm25_manifest_sha256': record_fingerprint(getattr(getattr(self.catalog, 'bm25_index', None), 'manifest', None)),
                    'catalog_exclusions_sha256': record_fingerprint(getattr(self.catalog, 'exclusions', None))}
                provider = getattr(self.model, 'delegate', self.model)
                record['model_configuration'] = (provider.public_configuration() if isinstance(provider, GLMDecisionModel)
                                                 else {'adapter': type(provider).__name__, 'configuration': 'not_reported'})
                self.last_run_id = self.run_records.append(self.session_id, record, secrets=(getattr(provider, 'api_key', ''),))
                reply.diagnostics['recording_status'] = 'saved'
            except (OSError, ValueError, TypeError, sqlite3.Error) as error:
                # A log failure cannot turn an already-committed write into a
                # seemingly failed transaction and induce another submission.
                self.last_run_id = None
                reply.diagnostics['recording_status'] = 'failed'
                reply.diagnostics['recording_error_type'] = type(error).__name__
        return reply

    def _keep_only_attempted_writes(self):
        turn = self._accepted_turn_for_run
        if turn is None:
            return
        writes = [message for message in turn['messages']
                  if message.get('role') == 'tool' and message.get('name') in {'draft_after_sales', 'submit_after_sales'}]
        turn['messages'] = [turn['messages'][0], *writes]
        turn['refs'] = {ref for message in writes for ref in json.loads(message['content']).get('evidence_refs', [])}
        if len(self.history) > 1 and (previous := self.history[-2].get('catalog_tasks')):
            turn['catalog_tasks'] = previous
        else:
            turn.pop('catalog_tasks', None)

    def _run_turn(self, message, *, checkpoints=None):
        if not isinstance(message, str) or not message.strip() or len(message) > 2000:
            return Reply("invalid_input")
        if self.model is None:
            return Reply("model_unconfigured")
        if checkpoints is not None and not checkpoints.start(
                self.access.user_id, input_sha256=value_hash(message), limits=self.limits,
                resume_binding=self._resume_binding(checkpoints) if self.resumable_turns else None,
                remaining=self._budget.remaining()):
            return Reply('runtime_unavailable', diagnostics={'reason': 'turn_checkpoint_create_failed'})

        preference = None
        if self.preference_store is not None and self._preference_owner == self.access.user_id:
            try:
                saved = self.preference_store.inspect(self.access.user_id, self.preference_domain)
            except (OSError, sqlite3.Error, ValueError, TypeError):
                self._preference_context_status = 'unavailable'
            else:
                if saved is not None and saved['active']:
                    preference = saved
                else:
                    self._preference_context_status = 'no_active_setting'
        revision = preference['revision'] if preference else None
        if self._forget_stale_preference_history(revision):
            self._history_reset_reason = 'saved_preference_changed_or_unavailable'

        permitted = TOOL_REGISTRY.get('search_orders').allows(owner_id=self.access.user_id,
                                                            order_read_granted=self.access.allow_order_reads)
        pending_writes = []
        if self.checkpoint_store is not None and permitted:
            try:
                pending_writes = self.checkpoint_store.unresolved_writes(self.access.user_id)
            except (OSError, sqlite3.Error, ValueError):
                return Reply('runtime_unavailable', diagnostics={'reason': 'pending_write_context_unavailable'})
        self._pending_write_count = len(pending_writes)
        waiting_summary = None
        summary_reader = getattr(self.after_sales, 'waiting_summary', None) if permitted else None
        if permitted and callable(summary_reader):
            try:
                waiting_summary = summary_reader(self.access)
            except (OSError, sqlite3.Error, ValueError, OrderDataUnavailable):
                return Reply('runtime_unavailable', diagnostics={'reason': 'after_sales_wait_inventory_unavailable'})
            self._waiting_draft_count = waiting_summary['total_pending_drafts']
        tools = self.tool_executor.discover(**self._tool_access())
        # The single-turn read-only verifier binds the full policy prefix.
        runtime_policy = POLICY
        if not self.tool_executor.allow_writes:
            runtime_policy += '\nThis session allows read operations only. The host grants no after-sales write capability.'
        else:
            runtime_policy = policy_for_tools(runtime_policy, tools)
        if self.resumable_turns:
            runtime_policy += ('\nAfter preparing a simulated draft, the host may pause the run for trusted review. '
                               'A host_after_sales_confirmation observation authorizes only its specific draft. '
                               'Use the submission tool only for that draft and only when the original request calls for it.')
        policy = runtime_policy + RUNTIME_CONTEXT_HEADER + json.dumps({
            "tools": {name: {key: spec[key] for key in ('arguments', 'required', 'effect')}
                      for name, spec in tools.items()},
            "catalog_domains": sorted(self.catalog.paths),
            "order_read_granted": permitted, "reference_at": self.access.reference_at.isoformat(),
            'simulated_price_history_configured': self.price_history is not None,
            'simulated_store_activity_configured': self.store_arrivals is not None,
            'durable_tool_checkpoints_enabled': self.checkpoint_store is not None,
            'history_reset_reason': getattr(self, '_history_reset_reason', None),
            "timezone": str(self.access.timezone),
            # Observed product titles and order/draft values already live in
            # tool-role history. Do not promote those untrusted observations
            # into the system policy through the host's UI/log summary.
            'knowledge_inventory': knowledge_inventory(self.knowledge_path or DEFAULT_GUIDES,
                                                       today=self._turn_knowledge_review_date) | self._knowledge_review(),
        }, ensure_ascii=False, separators=(',', ':'))
        messages = list(chain.from_iterable(turn["messages"] for turn in self.history))
        available_refs = set(chain.from_iterable(turn["refs"] for turn in self.history))
        turn = [{"role": "user", "content": message}]
        if pending_writes:
            turn.append(tool_message('host_pending_writes', {'status': 'reconciliation_required',
                'data': pending_writes, 'evidence_refs': [],
                'scope': 'same_checkpoint_database_owner_unresolved_writes_not_backend_outcomes'}))
        if self._waiting_draft_count:
            turn.append(tool_message('host_after_sales_waits', {'status': 'ok', 'data': after_sales_tool_view(waiting_summary),
                                                              'evidence_refs': []}))
        self.effective_policy, self.initial_messages = policy, [*messages, *turn]
        trace, refs, seen, memory = [], set(), set(), []
        active_search_tasks = {}

        def failed(status, reason=None):
            return self._failed_turn(turn, memory, trace, status, reason)

        try:
            selected = select_history(policy, self.history, turn, max_bytes=self.limits.max_message_bytes)
        except ContextTooLarge:
            return failed('budget_exhausted', 'model_input_bytes')
        if preference:
            info = {key: preference[key] for key in ('domain', 'budget_minor', 'currency', 'source', 'expires_at')}
            candidate = [*turn, tool_message('host_shopping_preference', {
                'status': 'ok', 'data': info, 'evidence_refs': [],
            })]
            try:
                expanded = select_history(policy, self.history, candidate, max_bytes=self.limits.max_message_bytes)
            except ContextTooLarge:
                expanded = None
            self._preference_context_status = 'omitted_for_budget'
            if expanded is not None and expanded.retained_turns == selected.retained_turns:
                turn, selected = candidate, expanded
                self._used_preference_revision = revision
                self._preference_context_status = 'included'
        catalog_tasks = self._catalog_tasks()
        for count in range(len(catalog_tasks), 0, -1):
            candidate = [*turn, tool_message(TASK_OBSERVATION, {
                'status': 'ok', 'data': catalog_tasks[-count:], 'evidence_refs': [],
            })]
            try:
                expanded = select_history(policy, self.history, candidate, max_bytes=self.limits.max_message_bytes)
            except ContextTooLarge:
                continue
            if expanded.retained_turns == selected.retained_turns:
                turn, selected = candidate, expanded
                break
        self._context_selection = selected
        policy, messages, available_refs = selected.policy, selected.messages, selected.evidence_refs
        self.effective_policy, self.initial_messages = policy, [*messages, *turn]
        return self._continue_turn({'policy': policy, 'messages': messages, 'turn': turn,
                                    'available_refs': sorted(available_refs), 'refs': [], 'trace': [],
                                    'seen': [], 'memory': [], 'active_search_tasks': [], 'step': 0}, checkpoints)

    def _failed_turn(self, turn, memory, trace, status, reason=None):
        writes = [(name, result) for name, result in memory if name in {'draft_after_sales', 'submit_after_sales'}]
        self._remember_turn([turn[0], *(tool_message(name, item) for name, item in writes)],
                            {ref for _, item in writes for ref in item.get('evidence_refs', [])})
        return Reply(status, trace=trace, diagnostics={'reason': reason} if reason else {})

    @staticmethod
    def _reply_error(decision, allowed_refs, trace):
        return default_validate_reply(decision, allowed_refs, trace)

    def _continue_turn(self, frame, checkpoints):
        turn = frame['turn']
        trace, memory = frame['trace'], frame['memory']
        seen, active_search_tasks = {tuple(item) for item in frame['seen']}, dict(frame['active_search_tasks'])
        catalog_tasks = exposed_catalog_tasks(turn)
        tools = self.tool_executor.discover(**self._tool_access())
        pending_task_meta = {}

        def point(step):
            return {'policy': frame['policy'], 'messages': frame['messages'], 'turn': turn, 'step': step,
                    'available_refs': sorted(frame['available_refs']), 'refs': sorted(frame['refs']), 'trace': trace,
                    'seen': sorted(seen), 'memory': memory, 'active_search_tasks': list(active_search_tasks.items()),
                    'initial_messages': self.initial_messages, 'execution_events': self.execution_events,
                    'model_calls': self.model_calls, 'waiting_draft_count': self._waiting_draft_count,
                    'knowledge_review_date': self._turn_knowledge_review_date.isoformat(),
                    'tool_calls': self._budget.tool_calls,
                    'history': [entry | {'refs': sorted(entry['refs'])} for entry in self.history]}

        def approved_write_guard(name, args, spec):
            if self._approved_draft is not None and spec.effect == 'write' and (
                    not self._approved_draft['submission_allowed'] or name != 'submit_after_sales'
                    or args['draft_id'] != self._approved_draft['request_id']):
                return {'status': 'forbidden', 'hint': 'The host approved only the draft bound to this run.'}
            return None

        def prepare_tool_call(name, requested, event):
            args = requested
            retained = {}
            task = None
            continued = None
            revised = set()
            if name == "search_catalog":
                try:
                    if reference := requested.get('continue_from'):
                        continued = (catalog_tasks or {}).get(reference)
                        args, retained, revised = continue_catalog_task(args, continued)
                    task, args, same_turn = prepare_catalog_search(
                        args, active_search_tasks, continued_task=continued['task_id'] if continued else None,
                        revised=revised)
                    retained.update(same_turn)
                except ValueError as error:
                    return args, {"status": "invalid_arguments", "hint": str(error)}
                if task is not None:
                    event["search_task"] = task
                if revised:
                    event['revised_catalog_conditions'] = sorted(revised)
            elif name in {'search_orders', 'analyze_orders'} and 'period' in requested:
                args = {key: value for key, value in requested.items() if key != "period"}
                args.update(resolve_order_period(self.access, requested["period"]))
            if args != requested:
                event["requested_arguments"] = requested
            event["arguments"] = args
            call_fingerprint = (name, json.dumps(args, sort_keys=True))
            filters = catalog_hard_conditions(args) if name == 'search_catalog' else None
            exhaustive = (('catalog_domain_without_eligible_products', json.dumps({
                'domain': args['domain'], 'category': args.get('category'), **filters,
            }, sort_keys=True)) if name == 'search_catalog' else None)
            pending_task_meta.clear()
            pending_task_meta.update(
                task=task, continued=continued, retained=retained, filters=filters, exhaustive=exhaustive,
            )
            if call_fingerprint in seen:
                return args, {"status": "duplicate_call"}
            if name == 'search_catalog' and exhaustive in seen:
                event['reused_catalog_eligibility'] = True
                return args, {
                    'status': 'no_match', 'data': [], 'evidence_refs': [],
                    'no_eligible_product_in_domain': True,
                    'hint': 'The same domain and hard conditions already yielded no listing with sufficient evidence. Rewording cannot change that check.',
                }
            seen.add(call_fingerprint)
            return args, None

        def after_tool_call(name, requested, args, result, event):
            meta = dict(pending_task_meta)
            pending_task_meta.clear()
            if name == "search_catalog" and result["status"] in {"ok", "no_match", "unavailable"} and 'filters' in meta:
                task = meta['task']
                continued = meta['continued']
                filters = meta['filters']
                active = active_search_tasks.get(task, {})
                task_id = continued['task_id'] if continued else active.get('_task_id') or f'search_{uuid4().hex}'
                parent = continued['reference'] if continued else active.get('_previous_reference')
                active_search_tasks[task] = filters | {'_task_id': task_id, '_previous_reference': parent}
                if filters and result['status'] == 'no_match' and result.get('no_eligible_product_in_domain') is True:
                    seen.add(meta['exhaustive'])
            if meta.get('retained'):
                event["retained_hard_conditions"] = meta['retained']
                result["retained_hard_conditions"] = meta['retained']
            if name == "search_catalog" and result["status"] in {"ok", "no_match"} and 'filters' in meta:
                task = meta['task']
                filters = meta['filters']
                active = active_search_tasks[task]
                result["search_conditions"] = {"search_task": task, **filters}
                result['catalog_task'] = {
                    'reference': f'search_{uuid4().hex}',
                    'task_id': active['_task_id'], 'previous_reference': active['_previous_reference'],
                    'domain': args['domain'], 'conditions': filters,
                    'product_ids': [card['product_id'] for card in result['data']],
                }
            if name in {'search_orders', 'analyze_orders'} and 'period' in requested and 'start' in args and 'end' in args:
                result["resolved_period"] = {
                    "period": requested["period"], "start": args["start"], "end": args["end"],
                }
            draft = result.get('data', {})
            if (self.resumable_turns and name == 'draft_after_sales' and result['status'] == 'ok'
                    and isinstance(draft, dict) and draft.get('state') in {'draft', 'confirmed'}
                    and draft.get('simulation') is True
                    and draft.get('draft_id') and draft.get('payload_sha256')):
                return {key: draft[key] for key in ('draft_id', 'payload_sha256', 'simulation')}
            return None

        def on_complete(decision, visible_turn):
            visible_memory = [(entry['name'], remembered_result(entry['name'], json.loads(entry['content'])))
                              for entry in visible_turn if entry['role'] == 'tool' and TOOL_REGISTRY.get(entry['name'])]
            visible_memory = [(name, item) for name, item in visible_memory if item is not None]
            retained = [turn[0], *(tool_message(name, item) for name, item in visible_memory),
                        {"role": "assistant", "content": decision['text']}]
            retained_refs = {ref for _, item in visible_memory for ref in item["evidence_refs"]}
            self._remember_turn(retained, retained_refs,
                                asked_clarification=decision['status'] == 'clarification_needed' and not trace)

        hooks = LoopHooks(
            prepare_tool_call=prepare_tool_call,
            after_tool_call=after_tool_call,
            project_context=project_catalog_context,
            summarize_tool_result=remembered_result,
            validate_reply=self._reply_error,
            build_reply_request=final_reply_request,
            context_projection_version=PROJECTION_VERSION,
            reply_context_version=FINAL_REPLY_CONTEXT_VERSION,
        )
        loop = AgentLoop(self.model, TOOL_REGISTRY, self.tool_runner, self.limits, hooks=hooks)
        return loop.run_steps(
            frame, budget=self._budget, tools=tools, access_provider=self._tool_access,
            model_calls=self.model_calls, execution_events=self.execution_events,
            checkpoints=checkpoints, resumable_turns=self.resumable_turns,
            pending_write_count=self._pending_write_count,
            approved_write_guard=approved_write_guard,
            build_checkpoint_frame=point,
            on_complete=on_complete,
            on_failed=partial(self._failed_turn, turn, memory, trace),
        )

    def _knowledge_review(self):
        day = self._turn_knowledge_review_date or self.knowledge_review_date or date.today()
        return {'review_date': day.isoformat(),
                'review_date_basis': 'pinned_replay' if self.knowledge_review_date is not None else 'turn_clock'}

    def _shopping_tools(self):
        # Resolve host-owned dependencies per call so revocation/backend changes
        # are never hidden in a stale adapter captured at construction.
        review = self._knowledge_review()
        knowledge_search = partial(search_buying_knowledge, path=self.knowledge_path or DEFAULT_GUIDES,
                                   today=date.fromisoformat(review['review_date']),
                                   open_query_policy=self.knowledge_open_query_policy)
        return ShoppingTools(self.catalog, self.orders, self.access,
                             after_sales=self.after_sales, knowledge_search=knowledge_search, knowledge_review=review,
                             approved_draft=self._approved_draft, price_history=self.price_history,
                             store_arrivals=self.store_arrivals)

    def _execute(self, name, arguments):
        return self.tool_executor.invoke(name, arguments, **self._tool_access())

    def _orders(self, arguments):
        return self._shopping_tools()._orders(arguments)
