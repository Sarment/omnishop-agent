from datetime import datetime
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.checkpoint_control import reconcile_after_sales, reconcile_submission
from omnishop.agent.runtime_binding import fingerprint
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.agent.tools import AccessContext, Orders
from omnishop.runtime.artifacts import COMPONENTS, VerifiedArtifact, build, save
from omnishop.runtime.recovery import RecoveryBlocked, stopped_worker
from omnishop.runtime.step_store import StepStore


ROOT = Path(__file__).parents[1]


@pytest.fixture
def fixture(tmp_path):
    fixture = json.loads((ROOT / 'data/eval/order_boundary_cases_v1.json').read_text())
    policy = json.loads((ROOT / 'configs/order_simulation_v3.json').read_text())
    orders_path, policy_path = tmp_path / 'orders.jsonl', tmp_path / 'policy.json'
    orders_path.write_text('\n'.join(json.dumps(row) for row in fixture['orders']))
    policy_path.write_text(json.dumps(policy))
    backend = tmp_path / 'sales.sqlite'
    access = AccessContext('CASE-A', datetime.fromisoformat(fixture['reference_at']), ZoneInfo('UTC'), True)
    sales = AfterSales(Orders(orders_path), policy, backend)
    key = sales.draft(access, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    assert sales.confirm(access, key)
    components = {name: {'files': [], 'config': {'fixture': True}} for name in COMPONENTS}
    components['tools']['config'] = {name: spec.declaration() for name, spec in TOOL_REGISTRY.specs.items()}
    components['policy'] = {'files': [orders_path.name, policy_path.name], 'config': {'runtime_binding': {
        'orders_file': orders_path.name, 'after_sales_enabled': True,
        'after_sales_policy_sha256': fingerprint(policy), 'reference_at': fixture['reference_at'], 'timezone': 'UTC'}}}
    artifact_path = tmp_path / 'artifact.json'
    save(build(tmp_path, components), artifact_path)
    artifact = VerifiedArtifact(artifact_path, root=tmp_path)
    store = StepStore(tmp_path / 'state.sqlite')
    run = store.create_run('CASE-A', artifact=artifact.artifact_id,
                           recovery_bindings={'after_sales_database_path_sha256': fingerprint(str(backend.resolve()))})
    return dict(store=store, run=run, key=key, artifact=artifact, orders=orders_path, policy=policy_path,
                backend=backend, sales=sales, access=access)


DRAFT_PLAN = {'order_id': 'CASE-A-1', 'line_no': 1, 'action': 'return', 'reason': '独立进程的新草稿。'}


def crash(fixture, cut, *, draft=False):
    f = fixture
    script = '''
import json,os,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from omnishop.agent.after_sales import AfterSales
from omnishop.agent.tools import Orders,AccessContext
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.runtime.step_store import StepStore
state,run,step,args,orders,policy,backend,reference,cut=sys.argv[1:]
arguments=json.loads(args)
store=StepStore(state)
spec=TOOL_REGISTRY.get({'submit':'submit_after_sales','draft':'draft_after_sales'}[step])
store.prepare(run,step,'CASE-A',artifact=store.inspect(run,'CASE-A')['artifact'],plan={'tool':spec.name,'declaration':spec.declaration(),'arguments':arguments})
assert store.claim(run,step,'CASE-A')['state']=='claimed'
if cut=='after':
    service=AfterSales(Orders(Path(orders)),json.loads(Path(policy).read_text()),backend)
    context=AccessContext('CASE-A',datetime.fromisoformat(reference),ZoneInfo('UTC'),True)
    receipt=getattr(service,step)(context,**arguments)
    assert receipt['state']=={'submit':'submitted','draft':'draft'}[step]
os._exit(31)
'''
    step = 'draft' if draft else 'submit'
    args = DRAFT_PLAN if draft else {'draft_id': f['key']}
    result = subprocess.run([sys.executable, '-c', script, f['store'].path, f['run'], step, json.dumps(args), str(f['orders']),
                             str(f['policy']), str(f['backend']), f['access'].reference_at.isoformat(), cut],
                            cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert result.returncode == 31, result.stderr


def recover(f, *, draft=False, **overrides):
    arguments = dict(owner='CASE-A', allow_reads=True, artifact=f['artifact'], orders_path=f['orders'],
                     policy_path=f['policy'], backend_path=f['backend'])
    arguments.update(overrides)
    if draft:
        return reconcile_after_sales(f['store'], f['run'], 'draft', tool='draft_after_sales', **arguments)
    return reconcile_submission(f['store'], f['run'], 'submit', **arguments)


def test_host_cli_reconciles_lost_receipt_using_real_backend_without_submission(fixture):
    f = fixture
    crash(f, 'after')
    result = subprocess.run([sys.executable, '-m', 'omnishop.agent.checkpoint_control', 'reconcile-submission',
        '--database', f['store'].path, '--run-id', f['run'], '--step-id', 'submit', '--demo-user', 'CASE-A',
        '--allow-order-reads', '--artifact', str(f['artifact'].path), '--root', str(f['artifact'].root),
        '--orders', str(f['orders']), '--policy', str(f['policy']), '--after-sales-db', str(f['backend'])],
        cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data['new_submission_performed'] is False and data['model_turn_resumed'] is False
    assert data['result']['data']['state'] == 'submitted'
    observed = f['store'].inspect(f['run'], 'CASE-A')
    assert observed['steps'][0]['state'] == 'finished'
    assert observed['events'][-1]['kind'] == 'step_reconciled'
    with sqlite3.connect(f['backend']) as db:
        assert db.execute("SELECT count(*) FROM requests WHERE status='submitted'").fetchone()[0] == 1


def test_dead_worker_before_write_cannot_be_falsely_marked_submitted(fixture):
    crash(fixture, 'before')
    with pytest.raises(RecoveryBlocked, match='no verified submitted receipt'):
        recover(fixture)
    assert fixture['store'].inspect(fixture['run'], 'CASE-A')['steps'][0]['state'] == 'running'
    assert fixture['sales'].lookup(fixture['access'], fixture['key'])['state'] == 'confirmed'


def test_cli_recovers_original_draft_without_creating_or_confirming_another(fixture):
    f = fixture
    crash(f, 'after', draft=True)
    assert f['store'].unresolved_writes('CASE-A')[0]['step_id'] == 'draft'
    before = Path(f['backend']).read_bytes()
    process = subprocess.run([sys.executable, '-m', 'omnishop.agent.checkpoint_control', 'reconcile-draft',
        '--database', f['store'].path, '--run-id', f['run'], '--step-id', 'draft', '--demo-user', 'CASE-A',
        '--allow-order-reads', '--artifact', str(f['artifact'].path), '--root', str(f['artifact'].root),
        '--orders', str(f['orders']), '--policy', str(f['policy']), '--after-sales-db', str(f['backend'])],
        cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result['new_draft_created'] is False and result['new_submission_performed'] is False
    observed = result['result']['data']
    assert observed['draft']['reason'] == DRAFT_PLAN['reason']
    assert observed['state'] == 'draft' and observed['confirmed_at'] is None
    assert observed['draft_id'] != f['key']  # same order line, different payload
    assert Path(f['backend']).read_bytes() == before
    record = f['store'].inspect(f['run'], 'CASE-A')
    assert record['steps'][0]['result']['data']['draft_id'] == observed['draft_id']
    assert f['store'].unresolved_writes('CASE-A') == []


def test_unrelated_draft_on_same_order_line_cannot_resolve_prewrite_crash(fixture):
    f = fixture
    crash(f, 'before', draft=True)
    with pytest.raises(RecoveryBlocked, match='no verified matching draft'):
        recover(f, draft=True)
    assert f['store'].unresolved_writes('CASE-A')[0]['state'] == 'running'
    with sqlite3.connect(f['backend']) as db:
        assert db.execute('SELECT id FROM requests').fetchall() == [(f['key'],)]


def test_recovery_refuses_exact_id_with_altered_payload(fixture):
    f = fixture
    crash(f, 'after', draft=True)
    with sqlite3.connect(f['backend']) as db:
        draft_id, raw = db.execute("SELECT id,payload FROM requests WHERE status='draft'").fetchone()
        payload = json.loads(raw) | {'reason': 'A different reason in the stored row'}
        db.execute('UPDATE requests SET payload=? WHERE id=?', (json.dumps(payload), draft_id))
    with pytest.raises(ValueError, match='payload does not match'):
        recover(f, draft=True)
    assert f['store'].unresolved_writes('CASE-A')[0]['state'] == 'running'


def test_draft_recovery_observes_current_state_after_independent_submit(fixture, monkeypatch):
    f = fixture
    crash(f, 'after', draft=True)
    with sqlite3.connect(f['backend']) as db:
        draft_id = db.execute("SELECT id FROM requests WHERE status='draft'").fetchone()[0]
    assert f['sales'].confirm(f['access'], draft_id)
    assert f['sales'].submit(f['access'], draft_id)['state'] == 'submitted'
    for name in ('draft', 'confirm', 'submit'):
        monkeypatch.setattr(AfterSales, name, lambda *args, **kwargs: pytest.fail('Recovery must only read the backend'))
    result = recover(f, draft=True)
    assert result['result']['data']['state'] == 'submitted'
    assert result['result']['data']['draft_id'] == draft_id
    assert result['new_submission_performed'] is False


def test_host_lookup_path_never_invokes_submit_even_as_an_idempotent_retry(fixture, monkeypatch):
    crash(fixture, 'after')
    def forbidden(*args, **kwargs):
        pytest.fail('Reconciliation must never call submit')
    monkeypatch.setattr(AfterSales, 'submit', forbidden)
    result = recover(fixture)
    assert result['result']['data']['state'] == 'submitted'
    assert result['new_submission_performed'] is False


def test_alive_worker_is_not_reconciled_even_with_a_backend_receipt(fixture):
    f = fixture
    spec = TOOL_REGISTRY.get('submit_after_sales')
    f['store'].prepare(f['run'], 'submit', 'CASE-A', artifact=f['artifact'].artifact_id,
                       plan={'tool': spec.name, 'declaration': spec.declaration(), 'arguments': {'draft_id': f['key']}})
    f['store'].claim(f['run'], 'submit', 'CASE-A')
    f['sales'].submit(f['access'], f['key'])
    with pytest.raises(RecoveryBlocked, match='PID is still present'):
        recover(f)
    assert f['store'].inspect(f['run'], 'CASE-A')['steps'][0]['state'] == 'running'


def test_recovery_rejects_wrong_owner_permission_or_backend_path(fixture, tmp_path):
    crash(fixture, 'after')
    with pytest.raises(PermissionError):
        recover(fixture, owner='CASE-B')
    with pytest.raises(PermissionError):
        recover(fixture, allow_reads=False)
    with pytest.raises(RecoveryBlocked, match='recorded local submission target'):
        recover(fixture, backend_path=tmp_path / 'other.sqlite')
    assert fixture['store'].inspect(fixture['run'], 'CASE-A')['steps'][0]['state'] == 'running'


@pytest.mark.parametrize('worker', [{}, {'worker_pid': 1, 'worker_host': 'other-host'},
    {'worker_pid': True, 'worker_host': socket.gethostname()}])
def test_legacy_remote_and_invalid_worker_identity_do_not_allow_automatic_recovery(worker):
    record = {'events': [{'step_id': 's', 'kind': 'step_started', 'payload': worker}]}
    with pytest.raises(RecoveryBlocked):
        stopped_worker(record, 's')


def test_inconclusive_process_probe_does_not_assume_worker_died(monkeypatch):
    def deny(pid, signal):
        raise PermissionError('process probe denied')
    monkeypatch.setattr(os, 'kill', deny)
    record = {'events': [{'step_id': 's', 'kind': 'step_started',
                          'payload': {'worker_pid': 123, 'worker_host': socket.gethostname()}}]}
    with pytest.raises(RecoveryBlocked, match='Cannot establish'):
        stopped_worker(record, 's')


def test_inspect_is_owner_bound_cancel_needs_no_read_grant_and_missing_db_is_not_created(fixture, tmp_path):
    f = fixture
    base = [sys.executable, '-m', 'omnishop.agent.checkpoint_control']
    inspect = subprocess.run([*base, 'inspect', '--database', f['store'].path, '--run-id', f['run'],
                               '--demo-user', 'CASE-B', '--allow-order-reads'], cwd=ROOT, capture_output=True, text=True)
    assert inspect.returncode == 1 and f['key'] not in inspect.stdout
    cancelled = subprocess.run([*base, 'cancel', '--database', f['store'].path, '--run-id', f['run'],
                                 '--demo-user', 'CASE-A'], cwd=ROOT, capture_output=True, text=True)
    assert cancelled.returncode == 0
    assert json.loads(cancelled.stdout)['hard_interrupt_performed'] is False
    assert f['store'].inspect(f['run'], 'CASE-A')['state'] == 'cancelled'
    missing = tmp_path / 'missing.sqlite'
    result = subprocess.run([*base, 'inspect', '--database', str(missing), '--run-id', f['run'],
                              '--demo-user', 'CASE-A', '--allow-order-reads'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1 and not missing.exists()
