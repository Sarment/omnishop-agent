from dataclasses import asdict
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.harness import Agent, TOOL_REGISTRY
from omnishop.agent.model import POLICY
from omnishop.agent.tools import AccessContext
from omnishop.runtime.artifacts import COMPONENTS, VerifiedArtifact, build, save
from omnishop.runtime.execution import ExecutionLimits, LimitExceeded
from omnishop.runtime.step_store import StepConflict, StepStore


class Model:
    def __init__(self, actions):
        self.actions, self.calls = iter(actions), 0

    def decide(self, policy, messages):
        self.calls += 1
        return next(self.actions)

    def public_configuration(self):
        return {'adapter': 'ScriptedModel', 'model': 'offline-fixture-only'}


READ = {'action': 'tool', 'name': 'get_products', 'arguments': {'references': ['B000000001']}}
ANSWER = {'action': 'reply', 'status': 'ok', 'text': 'Observed item.', 'citations': ['silver:B000000001:title']}
CONVERSATION = {'action': 'reply', 'status': 'conversation', 'text': 'Understood.', 'citations': []}


def pending_submission(store, owner='owner'):
    run = store.create_run(owner, artifact='older-fixture-artifact')
    plan = {'tool': 'submit_after_sales', 'declaration': TOOL_REGISTRY.get('submit_after_sales').declaration(),
            'arguments': {'draft_id': 'PRIVATE_PENDING_DRAFT'}}
    store.prepare(run, 'pending', owner, artifact='older-fixture-artifact', plan=plan)
    claim = store.claim(run, 'pending', owner)
    store.finish(run, 'pending', owner, claim['claim'], {'status': 'write_outcome_unknown'})
    return run


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import omnishop.agent.runtime_binding as binding_module
    from omnishop.agent.runtime_binding import runtime_binding
    monkeypatch.setattr(binding_module, 'DEFAULT_GUIDES', tmp_path / 'fixture-knowledge.json')
    source = tmp_path / 'fixture-input.txt'
    source.write_text('Selected fixture version')
    components = {key: {'files': [], 'config': {'fixture': True}} for key in COMPONENTS}
    components['source']['files'] = [source.name]
    components['tools']['config'] = {name: spec.declaration() for name, spec in TOOL_REGISTRY.specs.items()}
    components['prompt']['config'] = {'text': POLICY}
    components['budget']['config'] = asdict(ExecutionLimits())
    path = tmp_path / 'artifact.json'
    save(build(tmp_path, components), path)
    artifact = VerifiedArtifact(path, root=tmp_path)
    store = StepStore(tmp_path / 'checkpoints.sqlite')
    class Catalog:
        paths = {}
        calls = 0
        def get_products(self, ids):
            self.calls += 1
            with sqlite3.connect(store.path) as db:
                run = db.execute('SELECT id FROM task_runs ORDER BY rowid DESC LIMIT 1').fetchone()[0]
            assert store.inspect(run, 'owner')['steps'][-1]['state'] == 'running'
            return {'B000000001': {'parent_asin': 'B000000001', 'title': 'Observed item',
                                  'price': 10, 'currency': 'USD', 'category_path': []}}
    catalog = Catalog()
    access = AccessContext('owner', datetime(2026, 11, 17, tzinfo=timezone.utc), ZoneInfo('UTC'), True)
    serial = [0]
    def rebind(instance):
        serial[0] += 1
        observed = runtime_binding(root=tmp_path, model=instance.model, catalog=instance.catalog,
                                   orders=instance.orders, after_sales=instance.after_sales,
                                   access=instance.access, limits=instance.limits, policy=POLICY)
        for name, value in observed.items():
            components[name]['config']['runtime_binding'] = value
        selected = tmp_path / f'bound-artifact-{serial[0]}.json'
        save(build(tmp_path, components), selected)
        instance.checkpoint_artifact = VerifiedArtifact(selected, root=tmp_path)
    def make(actions):
        instance = Agent(catalog, SimpleNamespace(), access, Model(actions), checkpoint_store=store, checkpoint_artifact=artifact)
        rebind(instance)
        return instance
    make.rebind = rebind
    return make, store, catalog, source, artifact


def test_actual_agent_dispatch_checkpoints_before_handler_and_saves_result(setup):
    make, store, catalog, _, artifact = setup
    agent = make([READ, ANSWER])
    result = agent.run_turn('Read this linked item.')
    assert result.status == 'ok' and catalog.calls == 1
    checkpoint = result.diagnostics['checkpoint']
    record = store.inspect(checkpoint['run_id'], 'owner')
    assert record['artifact'] == agent.checkpoint_artifact.artifact_id
    assert record['steps'][0]['plan']['arguments'] == READ['arguments']
    assert record['steps'][0]['state'] == 'finished'
    assert record['steps'][0]['result']['data'][0]['title'] == 'Observed item'
    assert checkpoint['scope'] == 'tool_checkpoints_and_turn_reply_receipt'
    assert checkpoint['turn_receipt'] == 'reply_recorded'
    assert record['turn']['reply']['text'] == ANSWER['text']


def test_pending_snapshot_survives_six_turns_and_fresh_agent_without_becoming_system_instruction(setup):
    make, store, _, _, _ = setup
    original = pending_submission(store)
    agent = make([CONVERSATION] * 8)
    requests = []
    decide = agent.model.decide
    def capture(policy, messages):
        requests.append((policy, json.loads(json.dumps(messages))))
        return decide(policy, messages)
    agent.model.decide = capture
    for index in range(8):
        result = agent.run_turn(f'Public conversation {index}')
        assert result.diagnostics['checkpoint']['pending_write_context_count'] == 1
    assert len(agent.history) == 6
    for policy, messages in requests:
        assert 'PRIVATE_PENDING_DRAFT' not in policy
        observations = [m for m in messages if m.get('name') == 'host_pending_writes']
        assert len(observations) == 1 and observations[0]['role'] == 'tool'
        assert json.loads(observations[0]['content'])['data'][0]['run_id'] == original
    fresh = make([CONVERSATION])
    assert fresh.history == []
    assert fresh.run_turn('Continue after restart.').diagnostics['checkpoint']['pending_write_context_count'] == 1
    assert fresh.history[-1]['contains_private_context'] is True


def test_new_agent_cannot_submit_different_draft_while_old_write_is_uncertain(setup, monkeypatch):
    make, store, _, _, _ = setup
    pending_submission(store)
    instance = make([{'action': 'tool', 'name': 'submit_after_sales', 'arguments': {'draft_id': 'OTHER_DRAFT'}}, CONVERSATION])
    monkeypatch.setattr(instance, '_shopping_tools', lambda: pytest.fail('A handler must not be reached'))
    result = instance.run_turn('Try submitting again.')
    assert result.status == 'conversation'
    assert result.trace[0]['status'] == 'reconciliation_required'
    current = store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')
    assert current['steps'][0]['state'] == 'prepared'
    assert current['turn']['state'] == 'reply_recorded'
    assert store.claim(current['run_id'], current['steps'][0]['id'], 'owner')['state'] == 'run_closed'


def test_pending_context_read_failure_stops_before_model(setup, monkeypatch):
    make, store, _, _, _ = setup
    instance = make([CONVERSATION])
    monkeypatch.setattr(store, 'unresolved_writes', lambda owner: (_ for _ in ()).throw(sqlite3.OperationalError()))
    result = instance.run_turn('Continue.')
    assert result.status == 'runtime_unavailable'
    assert result.diagnostics['reason'] == 'pending_write_context_unavailable'
    assert instance.model.calls == 0


def test_revoked_access_skips_pending_disclosure_and_clears_dependent_history(setup, monkeypatch):
    make, store, _, _, _ = setup
    pending_submission(store)
    instance = make([CONVERSATION, CONVERSATION])
    assert instance.run_turn('Continue.').status == 'conversation'
    assert instance.history[-1]['contains_private_context'] is True
    instance._access = replace(instance.access, allow_order_reads=False)
    monkeypatch.setattr(store, 'unresolved_writes', lambda owner: pytest.fail('No private read after revocation'))
    result = instance.run_turn('Now public only.')
    assert result.status == 'conversation'
    assert result.diagnostics['history_reset_reason'] == 'private_history_permission_revoked'
    assert result.diagnostics['checkpoint']['pending_write_context_count'] == 0
    assert instance.history[-1]['contains_private_context'] is False


def test_pending_plan_body_cannot_be_dropped_to_fit_context(setup):
    make, store, _, _, _ = setup
    probe = make([CONVERSATION])
    baseline = probe.run_turn('Continue.').diagnostics['context']['initial_request_bytes']
    run = store.create_run('owner', artifact='older-fixture')
    declaration = TOOL_REGISTRY.get('draft_after_sales').declaration()
    plan = {'tool': 'draft_after_sales', 'declaration': declaration,
            'arguments': {'order_id': 'ORDER_1', 'line_no': 1, 'action': 'return', 'reason': 'x' * 500}}
    assert TOOL_REGISTRY.get('draft_after_sales').validator(plan['arguments']) is True
    store.prepare(run, 'write', 'owner', artifact='older-fixture', plan=plan)
    store.claim(run, 'write', 'owner')
    instance = make([CONVERSATION])
    instance.limits = replace(instance.limits, max_message_bytes=baseline + 100)
    make.rebind(instance)
    result = instance.run_turn('Continue.')
    assert result.status == 'budget_exhausted'
    assert instance.model.calls == 0


def test_pending_context_is_not_disclosed_to_another_owner(setup):
    make, store, _, _, _ = setup
    pending_submission(store, 'other-owner')
    instance = make([CONVERSATION])
    result = instance.run_turn('Continue.')
    assert result.diagnostics['checkpoint']['pending_write_context_count'] == 0
    assert 'PRIVATE_PENDING_DRAFT' not in str(instance.initial_messages)


def test_pending_snapshot_record_can_reconstruct_actual_model_request(setup, tmp_path):
    from omnishop.agent.run_records import RunRecords, verify_recorded_requests
    make, store, _, _, _ = setup
    pending_submission(store)
    instance = make([CONVERSATION])
    instance.run_records = RunRecords(tmp_path / 'runs.sqlite', owner_id='owner', include_content=True)
    assert instance.run_turn('Inspect pending work.').status == 'conversation'
    with sqlite3.connect(instance.run_records.path) as db:
        record = json.loads(db.execute('SELECT record FROM runs WHERE id=?', (instance.last_run_id,)).fetchone()[0])
    assert 'PRIVATE_PENDING_DRAFT' in str(record['initial_messages'])
    assert verify_recorded_requests(record)['status'] == 'verified'


def test_changed_artifact_stops_before_model_request_or_checkpoint_creation(setup):
    make, store, catalog, source, _ = setup
    agent = make([READ, ANSWER])
    source.write_text('Changed revision')
    result = agent.run_turn('Read item.')
    assert result.status == 'runtime_unavailable'
    assert agent.model.calls == catalog.calls == 0
    with sqlite3.connect(store.path) as db:
        assert db.execute('SELECT count(*) FROM task_runs').fetchone()[0] == 0


def test_checkpoint_runs_are_separate_per_turn_and_close_after_receipt(setup):
    make, store, catalog, _, _ = setup
    agent = make([READ, ANSWER, READ, ANSWER])
    first, second = agent.run_turn('Read.'), agent.run_turn('Read again.')
    assert first.diagnostics['checkpoint']['run_id'] != second.diagnostics['checkpoint']['run_id']
    assert catalog.calls == 2
    assert store.inspect(first.diagnostics['checkpoint']['run_id'], 'owner')['state'] == 'completed'


def test_plain_reply_has_a_turn_receipt_without_any_tool_attempt(setup):
    make, store, _, _, _ = setup
    agent = make([CONVERSATION])
    result = agent.run_turn('Hello.')
    run = store.recent_runs('owner')[0]
    assert run['turn_state'] == 'reply_recorded'
    saved = store.inspect(run['run_id'], 'owner')
    assert saved['steps'] == []
    assert saved['turn']['reply']['text'] == 'Understood.'
    assert result.diagnostics['checkpoint']['tool_attempts'] == 0
    with pytest.raises(StepConflict):
        store.finish_turn(run['run_id'], 'owner', {'status': 'conversation', 'text': 'replacement'})


def test_turn_creation_failure_stops_before_model(setup, monkeypatch):
    make, store, _, _, _ = setup
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError('checkpoint unavailable')
    monkeypatch.setattr(store, 'create_run', fail)
    agent = make([CONVERSATION])
    result = agent.run_turn('Hello.')
    assert result.diagnostics['reason'] == 'turn_checkpoint_create_failed'
    assert agent.model.calls == 0


def test_turn_receipt_failure_keeps_tool_receipt_and_actual_reply(setup, monkeypatch):
    make, store, _, _, _ = setup
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError('receipt storage unavailable')
    monkeypatch.setattr(store, 'finish_turn', fail)
    result = make([READ, ANSWER]).run_turn('Read.')
    assert result.text == ANSWER['text']
    assert result.diagnostics['checkpoint']['turn_receipt'] == 'reply_not_persisted'
    saved = store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')
    assert saved['steps'][0]['state'] == 'finished'
    assert saved['turn']['state'] == 'no_reply_recorded'


@pytest.mark.parametrize('cut', ['before_model', 'after_tool', 'after_receipt'])
def test_fresh_host_recovers_the_actual_state_after_process_exit(setup, tmp_path, cut):
    make, store, _, _, _ = setup
    artifact = make([]).checkpoint_artifact
    worker = r"""
from datetime import datetime, timezone
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo
from omnishop.agent.harness import Agent
from omnishop.agent.tools import AccessContext
from omnishop.runtime.artifacts import VerifiedArtifact
from omnishop.runtime.step_store import StepStore

root, db, artifact, cut = sys.argv[1:]
importlib.import_module('omnishop.agent.runtime_binding').DEFAULT_GUIDES = Path(root) / 'fixture-knowledge.json'

class Model:
    calls = 0
    last_request = {'prompt_tokens': 13, 'completion_tokens': 7}
    def public_configuration(self):
        return {'adapter': 'ScriptedModel', 'model': 'offline-fixture-only'}
    def decide(self, policy, messages):
        self.calls += 1
        if self.calls == 1:
            if cut == 'before_model':
                os._exit(51)
            return {'action': 'tool', 'name': 'get_products', 'arguments': {'references': ['B000000001']}}
        if cut == 'after_tool':
            os._exit(51)
        return {'action': 'reply', 'status': 'ok', 'text': 'Recovered stored reply.',
                'citations': ['silver:B000000001:title']}

class Store(StepStore):
    def finish_turn(self, *args, **kwargs):
        super().finish_turn(*args, **kwargs)
        os._exit(51)

product = {'parent_asin': 'B000000001', 'title': 'Persisted product',
           'price': 10, 'currency': 'USD', 'category_path': []}
catalog = SimpleNamespace(paths={}, get_products=lambda ids: {'B000000001': product})
access = AccessContext('owner', datetime(2026, 11, 17, tzinfo=timezone.utc), ZoneInfo('UTC'), True)
agent = Agent(catalog, SimpleNamespace(), access, Model(), checkpoint_store=Store(db),
              checkpoint_artifact=VerifiedArtifact(artifact, root=root))
agent.run_turn('UNRECORDED INPUT')
"""
    process = subprocess.run([sys.executable, '-c', worker, str(tmp_path), store.path, str(artifact.path), cut],
                             capture_output=True, text=True, timeout=10)
    assert process.returncode == 51, process.stderr
    assert process.stdout == ''
    base = [sys.executable, '-m', 'omnishop.agent.checkpoint_control']

    def read(operation, *args, owner='owner'):
        completed = subprocess.run([*base, operation, '--database', store.path, '--demo-user', owner,
                                    '--allow-order-reads', *args], capture_output=True, text=True, timeout=10)
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    assert read('list', owner='other') == {'runs': []}
    [run] = read('list', '--limit', '1')['runs']
    saved = read('inspect', '--run-id', run['run_id'])
    assert 'UNRECORDED INPUT' not in json.dumps(saved)
    assert len(saved['steps']) == (0 if cut == 'before_model' else 1)
    if cut != 'before_model':
        assert saved['steps'][0]['result']['data'][0]['title'] == 'Persisted product'
    if cut == 'after_receipt':
        assert run['turn_state'] == 'reply_recorded'
        assert saved['state'] == 'completed'
        assert saved['turn']['reply']['text'] == 'Recovered stored reply.'
    else:
        assert run['turn_state'] == 'no_reply_recorded'
        assert saved['turn']['reply'] is None
    accounting = saved['model_accounting']
    assert accounting['admitted_attempts'] == (1 if cut == 'before_model' else 2)
    assert accounting['remaining_model_attempts'] == (7 if cut == 'before_model' else 6)
    assert accounting['reported_tokens_lower_bound'] == {'before_model': 0, 'after_tool': 20, 'after_receipt': 40}[cut]
    assert accounting['unfinished_ordinals'] == {'before_model': [1], 'after_tool': [2], 'after_receipt': []}[cut]
    if cut != 'after_receipt':
        with pytest.raises(StepConflict, match='previous attempt is unresolved'):
            store.admit_model_attempt(run['run_id'], 'owner', '0' * 64)


@pytest.mark.parametrize('cut', ['stable', 'additional_tool', 'concurrent', 'inside_model', 'cancelled', 'revoked', 'expired'])
def test_fresh_process_continues_only_an_owned_stable_turn_with_remaining_budget(setup, tmp_path, cut):
    from time import sleep

    make, store, _, _, _ = setup
    artifact = make([]).checkpoint_artifact
    worker = r"""
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from omnishop.agent.harness import Agent
from omnishop.agent.tools import AccessContext
from omnishop.runtime.artifacts import VerifiedArtifact
from omnishop.runtime.step_store import StepConflict, StepStore

root, db, artifact, operation, cut, *run_id = sys.argv[1:]
importlib.import_module('omnishop.agent.runtime_binding').DEFAULT_GUIDES = Path(root) / 'fixture-knowledge.json'

class Model:
    calls = 0
    last_request = {'prompt_tokens': 13, 'completion_tokens': 7}

    def public_configuration(self):
        return {'adapter': 'ScriptedModel', 'model': 'offline-fixture-only'}

    def decide(self, policy, messages):
        self.calls += 1
        if operation == 'start':
            if self.calls > 1:
                os._exit(54)
            return {'action': 'tool', 'name': 'get_products', 'arguments': {'references': ['B000000001']}}
        assert messages[0]['content'] == 'Can you check one fixture listing?'
        if cut == 'additional_tool' and self.calls == 1:
            assert 'Stored fixture product' in messages[-1]['content']
            return {'action': 'tool', 'name': 'get_products', 'arguments': {'references': ['B000000002']}}
        if cut == 'additional_tool':
            assert self.calls == 2 and 'Another fixture product' in messages[-1]['content']
        else:
            assert self.calls == 1 and 'Stored fixture product' in messages[-1]['content']
        assert messages[-1]['role'] == 'tool'
        return {'action': 'reply', 'status': 'ok', 'text': 'Used saved evidence.',
                'citations': ['silver:B000000001:title']}

class Store(StepStore):
    def save_continuation(self, *args):
        saved = super().save_continuation(*args)
        if saved and operation == 'start' and args[-1]['step'] == 1 and cut != 'inside_model':
            os._exit(54)
        return saved

def get_products(ids):
    requested = list(ids)
    product = 'B000000001' if operation == 'start' else 'B000000002'
    assert requested == [product], 'Completed tool read was executed again'
    assert operation == 'start' or cut == 'additional_tool'
    title = 'Stored fixture product' if operation == 'start' else 'Another fixture product'
    return {product: {'parent_asin': product, 'title': title, 'price': 10, 'currency': 'USD', 'category_path': []}}

catalog = SimpleNamespace(paths={}, get_products=get_products)
access = AccessContext('owner', datetime(2026, 11, 17, tzinfo=timezone.utc), ZoneInfo('UTC'),
                       operation == 'start' or cut != 'revoked')
agent = Agent(catalog, SimpleNamespace(), access, Model(), checkpoint_store=Store(db),
              checkpoint_artifact=VerifiedArtifact(artifact, root=root), resumable_turns=True)
if operation == 'start':
    agent.run_turn('Can you check one fixture listing?')
else:
    try:
        from omnishop.runtime.execution import LimitExceeded
        from omnishop.runtime.recovery import RecoveryBlocked
        reply = agent.resume_turn(run_id[0])
    except (StepConflict, LimitExceeded, RecoveryBlocked) as error:
        print(json.dumps({'refused': getattr(error, 'reason', str(error)), 'model_calls': agent.model.calls}))
    else:
        print(json.dumps({'reply': reply.text, 'diagnostics': reply.diagnostics, 'model_calls': agent.model.calls}))
"""
    command = [sys.executable, '-c', worker, str(tmp_path), store.path, str(artifact.path)]
    original = subprocess.run([*command, 'start', cut], capture_output=True, text=True, timeout=12)
    assert original.returncode == 54, original.stderr
    [run] = store.recent_runs('owner')
    run_id = run['run_id']
    before = store.inspect(run_id, 'owner')
    assert 'Can you check one fixture listing?' not in json.dumps(before)
    assert before['turn']['continuation_state'] == ('advanced_past_boundary' if cut == 'inside_model' else 'boundary_saved')
    if cut == 'cancelled':
        store.cancel(run_id, 'owner')
        with sqlite3.connect(store.path) as db:
            assert db.execute('SELECT 1 FROM task_continuations WHERE run_id=?', (run_id,)).fetchone() is None
    if cut == 'expired':
        with sqlite3.connect(store.path) as db:
            db.execute('UPDATE task_continuations SET started_wall=started_wall-3600 WHERE run_id=?', (run_id,))
    sleep(0.1)
    if cut == 'concurrent':
        workers = [subprocess.Popen([*command, 'resume', cut, run_id], stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True) for _ in range(2)]
        outcomes = []
        for contender in workers:
            stdout, stderr = contender.communicate(timeout=12)
            assert contender.returncode == 0, stderr
            outcomes.append(json.loads(stdout))
        assert sorted(row['model_calls'] for row in outcomes) == [0, 1]
        outcome = next(row for row in outcomes if row['model_calls'])
    else:
        recovery = subprocess.run([*command, 'resume', cut, run_id], capture_output=True, text=True, timeout=12)
        assert recovery.returncode == 0, recovery.stderr
        outcome = json.loads(recovery.stdout)
    if cut not in ('stable', 'additional_tool', 'concurrent'):
        assert outcome['model_calls'] == 0
        assert outcome['refused'] == {'inside_model': 'Run advanced beyond its saved continuation point',
                                     'cancelled': 'Run has no continuation for this artifact and access',
                                     'revoked': 'Run has no continuation for this artifact and access',
                                     'expired': 'turn_deadline'}[cut]
        return
    extra = int(cut == 'additional_tool')
    assert outcome['reply'] == 'Used saved evidence.' and outcome['model_calls'] == 1 + extra
    assert outcome['diagnostics']['checkpoint']['resumed'] is True
    budget = outcome['diagnostics']['budget']
    assert budget['model_call_attempts'] == 2 + extra and budget['tool_execution_attempts'] == 1 + extra
    assert budget['reported_tokens'] == 40 + 20 * extra and budget['elapsed_seconds'] >= 0.1
    after = store.inspect(run_id, 'owner')
    assert after['state'] == 'completed' and after['turn']['reply']['text'] == outcome['reply']
    assert [step['id'] for step in after['steps']] == ['attempt-000001', 'attempt-000002'][:1+extra]
    assert after['model_accounting']['admitted_attempts'] == 2 + extra
    assert len([event for event in after['events'] if event['kind'] == 'turn_continuation_claimed']) == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute('SELECT 1 FROM task_continuations WHERE run_id=?', (run_id,)).fetchone() is None


@pytest.mark.parametrize('case', ['submit', 'expired', 'cancelled', 'write_receipt_recovery'])
def test_simulated_draft_wait_resumes_with_exact_host_confirmation(setup, tmp_path, case):
    from omnishop.agent.after_sales import AfterSales
    from omnishop.agent.tools import Orders

    make, store, _, _, _ = setup
    root = Path(__file__).parents[1]
    fixture = json.loads((root / 'data/eval/order_boundary_cases_v1.json').read_text())
    policy_path = root / 'configs/order_simulation_v3.json'
    policy = json.loads(policy_path.read_text())
    orders_path = tmp_path / 'orders.jsonl'
    orders_path.write_text(''.join(json.dumps(row) + '\n' for row in fixture['orders']))
    backend = tmp_path / 'sales.sqlite'
    access = AccessContext('CASE-A', datetime.fromisoformat(policy['reference_at']), ZoneInfo('UTC'), True)
    prompt = 'Prepare and submit the simulated return for the wrong color.'
    draft = {'action': 'tool', 'name': 'draft_after_sales',
             'arguments': {'order_id': 'CASE-A-1', 'line_no': 1, 'action': 'return', 'reason': 'Wrong color.'}}
    agent = make([draft])
    agent._access = access
    agent.orders = Orders(orders_path)
    agent.after_sales = AfterSales(agent.orders, policy, backend)
    agent.resumable_turns = True
    make.rebind(agent)
    waiting = agent.run_turn(prompt)
    assert waiting.status == 'waiting_confirmation' and agent.model.calls == 1
    request = waiting.diagnostics['confirmation']
    draft_id, digest = request['draft_id'], request['payload_sha256']
    run_id = waiting.diagnostics['checkpoint']['run_id']
    record = store.inspect(run_id, 'CASE-A')
    assert record['state'] == 'waiting_confirmation' and record['turn']['reply'] is None
    assert record['confirmation_wait'] == request
    assert agent.after_sales.lookup(access, draft_id)['state'] == 'draft'
    with pytest.raises(PermissionError):
        store.inspect(run_id, 'CASE-B')
    with pytest.raises(StepConflict, match='exact draft needs valid trusted confirmation'):
        agent.resume_turn(run_id)
    assert agent.model.calls == 1

    preview_cmd = [sys.executable, '-m', 'omnishop.agent', '--demo-user', 'CASE-A', '--allow-order-reads',
                   '--timezone', 'UTC', '--after-sales-db', str(backend), '--orders', str(orders_path),
                   '--policy', str(policy_path)]
    preview = subprocess.run([*preview_cmd, '--review-draft', draft_id], capture_output=True, text=True, timeout=12)
    assert preview.returncode == 0, preview.stderr
    shown = json.loads(preview.stdout)['request']
    assert shown['payload_sha256'] == digest and shown['draft']['reason'] == 'Wrong color.'
    wrong = subprocess.run([*preview_cmd, '--confirm-draft', draft_id, '--confirm-draft-hash', '0' * 64],
                           capture_output=True, text=True, timeout=12)
    assert wrong.returncode == 2 and agent.after_sales.lookup(access, draft_id)['state'] == 'draft'
    confirmed = subprocess.run([*preview_cmd, '--confirm-draft', draft_id, '--confirm-draft-hash', digest],
                               capture_output=True, text=True, timeout=12)
    assert confirmed.returncode == 0, confirmed.stderr
    assert json.loads(confirmed.stdout)['submission_performed'] is False
    assert agent.after_sales.lookup(access, draft_id)['confirmation_valid']

    if case == 'expired':
        with sqlite3.connect(backend) as db:
            db.execute("UPDATE requests SET confirmed_at='2026-01-01T00:00:00+00:00' WHERE id=?", (draft_id,))
        with pytest.raises(StepConflict, match='exact draft needs valid trusted confirmation'):
            agent.resume_turn(run_id)
        assert agent.model.calls == 1
        return
    if case == 'cancelled':
        store.cancel(run_id, 'CASE-A')
        with pytest.raises(StepConflict, match='no continuation'):
            agent.resume_turn(run_id)
        assert agent.model.calls == 1 and agent.after_sales.lookup(access, draft_id)['state'] == 'confirmed'
        return

    # A rival approved draft is not in the authority of the resumed run.
    rival = agent.after_sales.draft(access, 'CASE-A-1', 1, 'return', 'Another reason.')['draft_id']
    assert agent.after_sales.confirm(access, rival)
    with sqlite3.connect(store.path) as db:
        # Simulate a wait longer than the original active execution window.
        db.execute('UPDATE task_continuations SET started_wall=started_wall-3600')
    worker = r"""
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.harness import Agent
from omnishop.agent.run_records import RunRecords, verify_recorded_requests
from omnishop.agent.tools import AccessContext, Orders
from omnishop.runtime.artifacts import VerifiedArtifact
from omnishop.runtime.step_store import StepStore

root, db, artifact, backend, orders_file, policy_file, run, draft_id, rival, phase = sys.argv[1:]
importlib.import_module('omnishop.agent.runtime_binding').DEFAULT_GUIDES = Path(root) / 'fixture-knowledge.json'
policy = json.loads(Path(policy_file).read_text())
access = AccessContext('CASE-A', datetime.fromisoformat(policy['reference_at']), ZoneInfo('UTC'), True)
orders = Orders(Path(orders_file))

class Store(StepStore):
    def save_continuation(self, *args, **options):
        saved = super().save_continuation(*args, **options)
        if saved and phase == 'write_receipt_recovery' and args[-1]['step'] == 3:
            os._exit(72)
        return saved

class Model:
    calls = 0

    def public_configuration(self):
        return {'adapter': 'ScriptedModel', 'model': 'offline-fixture-only'}

    def decide(self, policy, messages):
        self.calls += 1
        observations = [json.loads(item['content'])['data'] for item in messages
                        if item.get('name') == 'host_after_sales_confirmation']
        observed = observations[-1]
        assert observed['request_id'] == draft_id
        if phase != 'recover' and self.calls <= 2:
            assert observed['submission_allowed'] is True
            target = rival if self.calls == 1 else draft_id
            if self.calls == 2:
                assert json.loads(messages[-1]['content'])['status'] == 'forbidden'
            return {'action': 'tool', 'name': 'submit_after_sales', 'arguments': {'draft_id': target}}
        receipt = next(json.loads(item['content'])['data'] for item in reversed(messages)
                       if item.get('name') == 'submit_after_sales' and 'submitted' in item['content'])
        assert receipt['state'] == 'submitted'
        if phase == 'recover':
            assert observed['submission_allowed'] is False
        return {'action': 'reply', 'status': 'ok', 'text': 'The simulated request was submitted.',
                'citations': ['after_sales:' + draft_id]}

model = Model()
agent = Agent(SimpleNamespace(paths={}), orders, access, model,
              after_sales=AfterSales(orders, policy, backend), checkpoint_store=Store(db),
              checkpoint_artifact=VerifiedArtifact(artifact, root=root), resumable_turns=True,
              run_records=RunRecords(Path(db).with_name('resume-runs.sqlite'), owner_id='CASE-A'))
answer = agent.resume_turn(run)
verified = verify_recorded_requests({'recording_mode': 'content_with_secret_redaction',
    'effective_policy': agent.effective_policy, 'initial_messages': agent.initial_messages,
    'execution_events': agent.execution_events})
print(json.dumps({'answer': answer.text, 'budget': answer.diagnostics['budget'],
                  'model_calls': model.calls, 'verified': verified['model_requests']}))
"""
    command = [sys.executable, '-c', worker, str(tmp_path), store.path, str(agent.checkpoint_artifact.path),
               str(backend), str(orders_path), str(policy_path), run_id, draft_id, rival]
    result = subprocess.run([*command, case], capture_output=True, text=True, timeout=12)
    if case == 'write_receipt_recovery':
        assert result.returncode == 72, result.stderr
        assert agent.after_sales.lookup(access, draft_id)['state'] == 'submitted'
        result = subprocess.run([*command, 'recover'], capture_output=True, text=True, timeout=12)
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)
    assert response['answer'] == 'The simulated request was submitted.'
    assert response['budget']['model_call_attempts'] == response['verified'] == 4
    assert response['budget']['tool_execution_attempts'] == 2
    assert response['model_calls'] == (1 if case == 'write_receipt_recovery' else 3)
    completed = store.inspect(run_id, 'CASE-A')
    assert completed['state'] == 'completed' and completed['confirmation_wait'] is None
    assert [step['plan']['tool'] for step in completed['steps']] == ['draft_after_sales', 'submit_after_sales']
    with sqlite3.connect(Path(store.path).with_name('resume-runs.sqlite')) as db:
        raw, = db.execute('SELECT record FROM runs').fetchone()
    trace = store.trace(run_id, 'CASE-A')
    diagnostics = json.loads(raw)['reply']['diagnostics']
    assert diagnostics['checkpoint']['run_id_sha256'] == trace['run_id_sha256']
    assert diagnostics['checkpoint']['resumed'] and trace['reply_recorded']
    assert trace['model_accounting']['admitted_attempts'] == 4
    claims = [event for event in trace['events'] if event['kind'] == 'turn_continuation_claimed']
    assert len(claims) == (2 if case == 'write_receipt_recovery' else 1)
    assert all(value not in raw and value not in json.dumps(trace) for value in (run_id, draft_id, prompt))
    with sqlite3.connect(backend) as db:
        assert db.execute("SELECT id FROM requests WHERE status='submitted'").fetchall() == [(draft_id,)]


def test_failed_checkpoint_prepare_prevents_tool_execution(setup, monkeypatch):
    make, store, catalog, _, _ = setup
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError('checkpoint write unavailable')
    monkeypatch.setattr(store, 'prepare', fail)
    agent = make([READ, CONVERSATION])
    result = agent.run_turn('Read.')
    assert catalog.calls == 0
    assert result.trace[0]['status'] == 'unavailable'
    assert result.diagnostics['checkpoint']['storage_error'] == 'checkpoint_storage_unavailable'


def test_known_receipt_is_preserved_when_checkpoint_finish_fails(setup, monkeypatch):
    make, store, catalog, _, _ = setup
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError('checkpoint lost after handler return')
    monkeypatch.setattr(store, 'finish', fail)
    result = make([READ, ANSWER]).run_turn('Read.')
    assert result.status == 'ok' and catalog.calls == 1
    assert result.diagnostics['checkpoint']['storage_error'] == 'result_not_persisted'
    assert store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')['steps'][0]['state'] == 'running'


def test_later_tool_is_blocked_after_receipt_cannot_be_checkpointed(setup, monkeypatch):
    make, store, catalog, _, _ = setup
    monkeypatch.setattr(store, 'finish', lambda *args, **kwargs: (_ for _ in ()).throw(sqlite3.OperationalError()))
    different = {'action': 'tool', 'name': 'get_products', 'arguments': {'references': ['B000000002']}}
    result = make([READ, different, CONVERSATION]).run_turn('Read two items.')
    assert catalog.calls == 1
    assert result.trace[1]['status'] == 'unavailable'


def test_checkpoint_options_require_owner_and_verified_artifact(setup):
    make, store, catalog, _, artifact = setup
    access = AccessContext(None, datetime(2026, 11, 17, tzinfo=timezone.utc), ZoneInfo('UTC'))
    with pytest.raises(ValueError):
        Agent(catalog, SimpleNamespace(), access, checkpoint_store=store, checkpoint_artifact=artifact)
    with pytest.raises(ValueError):
        Agent(catalog, SimpleNamespace(), access, checkpoint_store=store)


@pytest.mark.parametrize('interruption', ['checkpoint_failure', 'cancel'])
def test_actual_submitted_receipt_survives_interruption_without_resubmission(setup, tmp_path, monkeypatch, interruption):
    from omnishop.agent.after_sales import AfterSales
    from omnishop.agent.tools import Orders
    make, store, _, _, _ = setup
    root = Path(__file__).parents[1]
    fixture = json.loads((root / 'data/eval/order_boundary_cases_v1.json').read_text())
    order = fixture['orders'][0] | {'user_id': 'owner'}
    path = tmp_path / 'orders.jsonl'
    path.write_text(json.dumps(order))
    policy = json.loads((root / 'configs/order_simulation_v3.json').read_text())
    access = AccessContext('owner', datetime.fromisoformat(fixture['reference_at']), ZoneInfo('UTC'), True)
    service = AfterSales(Orders(path), policy, tmp_path / 'sales.sqlite')
    key = service.draft(access, order['order_id'], 1, 'return', 'Wrong color.')['draft_id']
    assert service.confirm(access, key)
    action = {'action': 'tool', 'name': 'submit_after_sales', 'arguments': {'draft_id': key}}
    answer = {'action': 'reply', 'status': 'ok', 'text': 'The simulated request was submitted.',
              'citations': [f'after_sales:{key}']}
    instance = make([action, answer])
    instance.orders, instance.after_sales, instance._access = service.orders, service, access
    make.rebind(instance)
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError('checkpoint database unavailable after submission')
    original_finish = store.finish
    def cancel_before_finish(run_id, step_id, owner, claim, value):
        store.cancel(run_id, owner)
        return original_finish(run_id, step_id, owner, claim, value)
    monkeypatch.setattr(store, 'finish', fail if interruption == 'checkpoint_failure' else cancel_before_finish)
    result = instance.run_turn('Submit the approved simulated request.')
    assert service.lookup(access, key)['state'] == 'submitted'
    saved = store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')
    from omnishop.agent.runtime_binding import fingerprint
    assert saved['events'][0]['payload']['recovery_bindings']['after_sales_database_path_sha256'] == fingerprint(str(Path(service.database).resolve()))
    if interruption == 'checkpoint_failure':
        assert result.status == 'ok'
        assert result.diagnostics['checkpoint']['storage_error'] == 'result_not_persisted'
        assert saved['steps'][0]['state'] == 'running'
    else:
        assert result.status == 'cancelled' and instance.model.calls == 1
        assert saved['turn']['reply']['status'] == 'cancelled'
        assert saved['steps'][0]['result']['data']['state'] == 'submitted'
        retained = instance.history[-1]['messages'][-1]
        assert retained['name'] == 'submit_after_sales'
        assert json.loads(retained['content'])['data']['state'] == 'submitted'
    with sqlite3.connect(service.database) as db:
        assert db.execute("SELECT count(*) FROM requests WHERE status='submitted'").fetchone()[0] == 1


@pytest.mark.parametrize('arguments', [[], ['--checkpoint-content'], ['--checkpoint-artifact', 'missing.json']])
def test_cli_requires_explicit_plaintext_opt_in_and_companion_options(tmp_path, arguments):
    path = tmp_path / 'must-not-be-created.sqlite'
    result = subprocess.run([sys.executable, '-m', 'omnishop.agent', '--checkpoint-db', str(path),
                             '--message', 'No model should run', *arguments],
                            cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert 'Checkpoints require' in result.stderr
    assert not path.exists()


def test_host_cancelled_tool_run_does_not_crash_or_execute_another_tool(setup, monkeypatch):
    make, store, catalog, _, _ = setup
    original = catalog.get_products
    def cancel_after_first_call(ids):
        result = original(ids)
        with sqlite3.connect(store.path) as db:
            run = db.execute('SELECT id FROM task_runs ORDER BY rowid DESC LIMIT 1').fetchone()[0]
        store.cancel(run, 'owner')
        return result
    monkeypatch.setattr(catalog, 'get_products', cancel_after_first_call)
    different = {'action': 'tool', 'name': 'get_products', 'arguments': {'references': ['B000000002']}}
    instance = make([READ, different, CONVERSATION])
    result = instance.run_turn('Read two items.')
    assert result.status == 'cancelled' and catalog.calls == 1
    assert instance.model.calls == 1
    saved = store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')
    assert saved['steps'][0]['state'] == 'finished'
    assert saved['turn']['reply']['status'] == 'cancelled'


@pytest.mark.parametrize('late_response', ['decision', 'timeout'])
def test_independent_host_cancellation_stops_late_model_decision_and_retry(setup, monkeypatch, late_response):
    make, store, catalog, _, _ = setup
    agent = make([])
    def decide(policy, messages):
        agent.model.calls += 1
        run = store.recent_runs('owner')[0]['run_id']
        process = subprocess.run([sys.executable, '-m', 'omnishop.agent.checkpoint_control', 'cancel',
                                  '--database', store.path, '--run-id', run, '--demo-user', 'owner'],
                                 capture_output=True, text=True, timeout=10)
        assert process.returncode == 0, process.stderr
        if late_response == 'timeout':
            raise TimeoutError('Retryable response lost')
        return READ
    monkeypatch.setattr(agent.model, 'decide', decide)
    result = agent.run_turn('Read item.')
    assert result.status == 'cancelled'
    assert agent.model.calls == 1 and catalog.calls == 0
    saved = store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')
    assert saved['state'] == 'cancelled' and saved['steps'] == []
    assert saved['turn']['reply']['status'] == 'cancelled'


def test_cancellation_winning_receipt_transaction_discards_accepted_answer(setup, monkeypatch):
    make, store, _, _, _ = setup
    original = store.finish_turn
    def cancel_then_record(run_id, owner, reply):
        assert reply['text'] == CONVERSATION['text']
        store.cancel(run_id, owner)
        return original(run_id, owner, reply)
    monkeypatch.setattr(store, 'finish_turn', cancel_then_record)
    agent = make([CONVERSATION])
    result = agent.run_turn('Hello.')
    assert result.status == 'cancelled' and result.text is None
    saved = store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')
    assert saved['turn']['reply']['status'] == 'cancelled'
    assert saved['turn']['reply']['text'] is None
    assert agent.history[-1]['messages'] == [{'role': 'user', 'content': 'Hello.'}]


def test_missing_checkpoint_admission_state_stops_before_call(setup, monkeypatch):
    make, store, _, _, _ = setup
    def unavailable(*args):
        raise sqlite3.OperationalError('Can no longer read run state')
    monkeypatch.setattr(store, 'admit_model_attempt', unavailable)
    agent = make([CONVERSATION])
    result = agent.run_turn('Hello.')
    assert result.status == 'runtime_unavailable'
    assert result.diagnostics['reason'] == 'checkpoint_model_admission_unavailable'
    assert agent.model.calls == 0
    assert result.diagnostics['budget']['model_call_attempts'] == 0


def test_model_usage_save_failure_keeps_admission_and_prevents_tool_dispatch(setup, monkeypatch):
    make, store, catalog, _, _ = setup
    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError('Cannot save model usage receipt')
    monkeypatch.setattr(store, 'finish_model_attempt', unavailable)
    agent = make([READ])
    result = agent.run_turn('Read a product.')
    assert result.status == 'runtime_unavailable'
    assert result.diagnostics['checkpoint']['storage_error'] == 'model_receipt_not_persisted'
    assert agent.model.calls == 1 and catalog.calls == 0
    saved = store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')
    assert saved['state'] == 'active' and saved['steps'] == []
    assert saved['turn']['state'] == 'reply_recorded'
    assert saved['model_accounting']['unfinished_ordinals'] == [1]


def test_model_retries_preserve_partially_reported_usage(setup, monkeypatch):
    make, store, _, _, _ = setup
    agent = make([])
    def decide(policy, messages):
        agent.model.calls += 1
        if agent.model.calls == 1:
            agent.model.last_request = {'prompt_tokens': 11, 'completion_tokens': False}
            raise TimeoutError()
        agent.model.last_request = {'prompt_tokens': 13, 'completion_tokens': 7}
        return CONVERSATION
    monkeypatch.setattr(agent.model, 'decide', decide)
    result = agent.run_turn('Hello.')
    assert result.status == 'conversation'
    saved = store.inspect(result.diagnostics['checkpoint']['run_id'], 'owner')
    accounting = saved['model_accounting']
    assert accounting['admitted_attempts'] == 2
    assert accounting['completed_attempts_with_missing_usage'] == 1
    assert accounting['reported_tokens_lower_bound'] == result.diagnostics['budget']['reported_tokens'] == 31
    assert accounting['unfinished_ordinals'] == []


@pytest.mark.parametrize(('max_calls', 'max_tokens', 'reason'),
                         [(1, None, 'model_call_limit'), (2, 20, 'reported_token_limit')])
def test_persisted_model_limits_survive_reopening_store(setup, max_calls, max_tokens, reason):
    _, store, _, _, artifact = setup
    run_id = store.create_run('owner', artifact=artifact.artifact_id, input_sha256='0' * 64,
                             model_limits={'max_model_calls': max_calls, 'max_reported_tokens': max_tokens})
    ordinal = store.admit_model_attempt(run_id, 'owner', '1' * 64)
    store.finish_model_attempt(run_id, 'owner', ordinal, status='ok',
                               metadata={'prompt_tokens': 13, 'completion_tokens': 7})
    reopened = StepStore(store.path)
    with pytest.raises(LimitExceeded) as caught:
        reopened.admit_model_attempt(run_id, 'owner', '1' * 64)
    assert caught.value.reason == reason
    assert reopened.inspect(run_id, 'owner')['model_accounting']['admitted_attempts'] == 1


def test_checkpoint_without_token_cap_admits_next_call_and_keeps_usage(setup):
    _, store, _, _, artifact = setup
    run_id = store.create_run('owner', artifact=artifact.artifact_id, input_sha256='0' * 64,
                             model_limits={'max_model_calls': 2, 'max_reported_tokens': None})
    ordinal = store.admit_model_attempt(run_id, 'owner', '1' * 64)
    store.finish_model_attempt(run_id, 'owner', ordinal, status='ok',
                               metadata={'prompt_tokens': 30_000, 'completion_tokens': 161})
    reopened = StepStore(store.path)
    assert reopened.admit_model_attempt(run_id, 'owner', '2' * 64) == 2
    accounting = reopened.inspect(run_id, 'owner')['model_accounting']
    assert accounting['reported_tokens_lower_bound'] == 30_161
    assert accounting['unfinished_ordinals'] == [2]


@pytest.mark.parametrize('changed', ['model', 'budget', 'weight', 'rank_constant', 'exclusions',
    'catalog_path', 'order_path', 'vector_manifest', 'bm25_manifest', 'query_encoder',
    'after_sales', 'reference_at', 'timezone', 'knowledge_path', 'prompt'])
def test_loaded_runtime_drift_is_rejected_even_when_declared_files_are_unchanged(setup, tmp_path, monkeypatch, changed):
    import omnishop.agent.harness as harness_module
    import omnishop.agent.runtime_binding as binding_module
    make, store, catalog, _, _ = setup
    instance = make([READ, ANSWER])
    if changed == 'model':
        monkeypatch.setattr(instance.model, 'public_configuration', lambda: {'adapter': 'different-model'})
    elif changed == 'budget': instance.limits = replace(instance.limits, max_model_calls=999)
    elif changed == 'weight': catalog.bm25_weight = 0.5
    elif changed == 'rank_constant': catalog.rrf_rank_constant = 10
    elif changed == 'exclusions': catalog.exclusions = {'B000000001': 'Electronics'}
    elif changed == 'catalog_path': catalog.paths = {'Electronics': tmp_path / 'another-products.jsonl'}
    elif changed == 'order_path': instance.orders = SimpleNamespace(path=tmp_path / 'another-orders.jsonl')
    elif changed == 'vector_manifest': catalog.vector_index = SimpleNamespace(manifest={'model': 'different'})
    elif changed == 'bm25_manifest': catalog.bm25_index = SimpleNamespace(manifest={'model': 'different'})
    elif changed == 'query_encoder': catalog.query_encoder = SimpleNamespace(model='different', url='http://127.0.0.1:99/v1/embeddings', timeout=1)
    elif changed == 'after_sales': instance.after_sales = SimpleNamespace(policy={'version': 'different-policy'})
    elif changed == 'reference_at': instance._access = replace(instance.access, reference_at=datetime(2026, 11, 18, tzinfo=timezone.utc))
    elif changed == 'timezone': instance._access = replace(instance.access, timezone=ZoneInfo('Europe/Paris'))
    elif changed == 'knowledge_path': monkeypatch.setattr(binding_module, 'DEFAULT_GUIDES', tmp_path / 'different-knowledge.json')
    elif changed == 'prompt': monkeypatch.setattr(harness_module, 'POLICY', 'Changed prompt')
    result = instance.run_turn('Read item.')
    assert result.status == 'runtime_unavailable'
    assert result.diagnostics['reason'] == 'checkpoint_artifact_mismatch'
    assert instance.model.calls == catalog.calls == 0
    with sqlite3.connect(store.path) as db:
        assert db.execute('SELECT count(*) FROM task_runs').fetchone()[0] == 0


def test_missing_public_model_configuration_is_not_silently_accepted(setup, monkeypatch):
    make, _, catalog, _, _ = setup
    instance = make([READ, ANSWER])
    monkeypatch.setattr(instance.model, 'public_configuration', None)
    assert instance.run_turn('Read.').status == 'runtime_unavailable'
    assert instance.model.calls == catalog.calls == 0


def test_glm_endpoint_identity_is_bound_without_exposing_credentials():
    from omnishop.agent.model import GLMDecisionModel
    model = GLMDecisionModel('test-secret-must-not-appear', reasoning_effort='low')
    first = model.public_configuration()
    assert 'test-secret-must-not-appear' not in json.dumps(first)
    model.base_url = 'https://other.example.invalid/chat/completions'
    assert model.public_configuration()['endpoint_sha256'] != first['endpoint_sha256']
