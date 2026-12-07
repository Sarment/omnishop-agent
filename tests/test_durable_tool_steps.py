from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from omnishop.runtime.durable_tools import DurableTools
from omnishop.runtime.step_store import StepConflict, StepStore, canonical
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.tool_registry import ToolRegistry, ToolSpec


def tool(write=False, private=False):
    return ToolSpec('sample', '1.0.0', {'value': 'request value'}, ('value',),
                    'owned_orders' if private else 'public', 'write' if write else 'read',
                    not write, lambda args: type(args.get('value')) is int)


def runtime(tmp_path, handler, *, spec=None):
    store = StepStore(tmp_path / 'state.sqlite')
    executor = ToolExecutor(ToolRegistry([spec or tool()]), {'sample': handler})
    run_id = store.create_run('owner', artifact='host-artifact-v1')
    return DurableTools(executor, store, artifact='host-artifact-v1'), store, run_id


def test_read_only_executor_refuses_write_before_checkpoint_admission(tmp_path):
    registry = ToolRegistry([tool(write=True)])
    executor = ToolExecutor(registry, {'sample': lambda args: pytest.fail('Write handler ran')},
                            allow_writes=False)
    store = StepStore(tmp_path / 'state.sqlite')
    run = store.create_run('owner', artifact='read-only-fixture')
    engine = DurableTools(executor, store, artifact='read-only-fixture')
    assert execute(engine, run)['result']['status'] == 'forbidden'
    assert store.inspect(run, 'owner')['steps'] == []


@pytest.mark.parametrize('cancelled', [False, True])
def test_uncertain_write_blocks_new_run_and_artifact_until_host_reconciles(tmp_path, cancelled):
    calls = []
    engine, store, run = runtime(tmp_path, lambda args: calls.append(args) or {'status': 'write_outcome_unknown'}, spec=tool(write=True))
    assert execute(engine, run)['step_state'] == 'uncertain'
    if cancelled:
        store.cancel(run, 'owner')
    engine.artifact = 'host-artifact-v2'
    newer = store.create_run('owner', artifact=engine.artifact)
    outcome = execute(engine, newer, value=2)
    assert outcome['step_state'] == 'blocked_by_unresolved_write'
    assert outcome['result']['status'] == 'reconciliation_required'
    assert len(calls) == 1
    pending = StepStore(store.path).unresolved_writes('owner')
    assert pending == [{'run_id': run, 'step_id': 'step-1', 'state': 'uncertain',
                        'artifact_id': 'host-artifact-v1', 'tool': 'sample', 'arguments': {'value': 1}}]
    assert store.unresolved_writes('other-owner') == []
    step = store.inspect(run, 'owner')['steps'][0]
    store.reconcile(run, 'step-1', 'owner', expected_plan_sha256=sha256(canonical(step['plan']).encode()).hexdigest(),
                    result={'status': 'ok'}, observation='Explicit offline fixture host observation')
    assert store.unresolved_writes('owner') == []
    assert execute(engine, newer, value=2)['step_state'] == 'uncertain'
    assert len(calls) == 2


def test_running_read_does_not_block_write_and_pending_write_does_not_block_read(tmp_path):
    engine, store, run = runtime(tmp_path, lambda args: {'status': 'ok'}, spec=tool(write=True))
    read_plan = {'tool': 'sample', 'declaration': tool().declaration(), 'arguments': {'value': 0}}
    store.prepare(run, 'read', 'owner', artifact=engine.artifact, plan=read_plan)
    assert store.claim(run, 'read', 'owner')['state'] == 'claimed'
    assert execute(engine, run)['step_state'] == 'finished'
    write_plan = {'tool': 'sample', 'declaration': tool(write=True).declaration(), 'arguments': {'value': 2}}
    store.prepare(run, 'pending', 'owner', artifact=engine.artifact, plan=write_plan)
    store.claim(run, 'pending', 'owner')
    reader = DurableTools(ToolExecutor(ToolRegistry([tool()]), {'sample': lambda args: {'status': 'ok'}}), store, artifact=engine.artifact)
    assert execute(reader, run, step='another-read')['step_state'] == 'finished'


def test_two_independent_processes_claiming_different_runs_cannot_start_parallel_writes(tmp_path):
    store = StepStore(tmp_path / 'concurrent.sqlite')
    runs = [store.create_run('owner', artifact='fixture') for _ in range(2)]
    plan = {'tool': 'sample', 'declaration': tool(write=True).declaration(), 'arguments': {'value': 1}}
    for run in runs:
        store.prepare(run, 's', 'owner', artifact='fixture', plan=plan)
    code = "from omnishop.runtime.step_store import StepStore; import json,sys; print(json.dumps(StepStore(sys.argv[1]).claim(sys.argv[2], 's', 'owner')))"
    workers = [subprocess.Popen([sys.executable, '-c', code, store.path, run], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True) for run in runs]
    results = []
    for worker in workers:
        stdout, stderr = worker.communicate(timeout=10)
        assert worker.returncode == 0, stderr
        results.append(json.loads(stdout)['state'])
    assert sorted(results) == ['blocked_by_unresolved_write', 'claimed']


def test_different_owner_write_is_not_blocked_by_someone_elses_pending_plan(tmp_path):
    engine, store, run = runtime(tmp_path, lambda args: {'status': 'write_outcome_unknown'}, spec=tool(write=True))
    execute(engine, run)
    other = store.create_run('other-owner', artifact=engine.artifact)
    assert execute(engine, other, owner='other-owner')['step_state'] == 'uncertain'
    assert len(store.unresolved_writes('owner')) == len(store.unresolved_writes('other-owner')) == 1


def execute(engine, run_id, *, step='step-1', value=1, owner='owner', grant=True):
    return engine.execute(run_id, step, 'sample', {'value': value}, owner_id=owner, order_read_granted=grant)


def test_finished_result_survives_restart_and_no_handler_is_repeated(tmp_path):
    calls = []
    engine, store, run = runtime(tmp_path, lambda args: calls.append(1) or {'status': 'ok', 'data': args})
    first = execute(engine, run)
    engine.store = StepStore(store.path)
    second = execute(engine, run)
    assert first['replayed'] is False and second['replayed'] is True
    assert second['result'] == first['result'] and calls == [1]
    record = store.inspect(run, 'owner')
    assert [event['kind'] for event in record['events']] == ['run_created', 'step_prepared', 'step_started', 'step_finished']
    assert record['steps'][0]['state'] == 'finished'
    assert os.stat(store.path).st_mode & 0o777 == 0o600


def test_two_workers_cannot_claim_one_side_effect_twice(tmp_path):
    calls = []
    engine, store, run = runtime(tmp_path, lambda args: calls.append(1) or {'status': 'ok'}, spec=tool(write=True))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: execute(engine, run), range(2)))
    assert calls == [1]
    assert sum(not row.get('replayed') and row['step_state'] == 'finished' for row in results) == 1
    assert all(row['step_state'] in {'running', 'finished'} for row in results)


@pytest.mark.parametrize('change', ['arguments', 'tool_version', 'artifact'])
def test_step_identity_cannot_be_reused_for_a_different_invocation(tmp_path, change):
    engine, store, run = runtime(tmp_path, lambda args: {'status': 'ok'})
    execute(engine, run)
    if change == 'tool_version':
        engine.executor = ToolExecutor(ToolRegistry([replace(tool(), version='2.0.0')]), {'sample': lambda args: pytest.fail('Must not run')})
    elif change == 'artifact':
        engine.artifact = 'different-artifact'
    with pytest.raises(StepConflict):
        execute(engine, run, value=2 if change == 'arguments' else 1)


def test_replayed_private_result_still_requires_permission_and_owner(tmp_path):
    engine, store, run = runtime(tmp_path, lambda args: {'status': 'ok', 'data': 'private'}, spec=tool(private=True))
    execute(engine, run)
    assert execute(engine, run, grant=False)['result'] == {'status': 'forbidden'}
    with pytest.raises(PermissionError):
        execute(engine, run, owner='someone-else')
    with pytest.raises(PermissionError):
        store.inspect(run, 'someone-else')


def test_cancelled_run_stops_prepared_steps_but_keeps_late_receipt(tmp_path):
    engine, store, run = runtime(tmp_path, lambda args: {'status': 'ok'}, spec=tool(write=True))
    spec = engine.executor.registry.get('sample')
    plan = {'tool': 'sample', 'declaration': spec.declaration(), 'arguments': {'value': 1}}
    store.prepare(run, 'started', 'owner', artifact=engine.artifact, plan=plan)
    claim = store.claim(run, 'started', 'owner')['claim']
    store.prepare(run, 'prepared', 'owner', artifact=engine.artifact, plan=plan)
    store.cancel(run, 'owner')
    assert store.claim(run, 'prepared', 'owner')['state'] == 'cancelled'
    store.finish(run, 'started', 'owner', claim, {'status': 'ok', 'data': 'late commit receipt'})
    assert store.inspect(run, 'owner')['steps'][0]['result']['data'] == 'late commit receipt'
    with pytest.raises(StepConflict):
        execute(engine, run, step='new')
    with pytest.raises(StepConflict):
        store.complete(run, 'owner')


def test_wrong_claim_cannot_commit_a_step_or_event(tmp_path):
    engine, store, run = runtime(tmp_path, lambda args: {'status': 'ok'})
    spec = tool()
    store.prepare(run, 's', 'owner', artifact=engine.artifact,
                  plan={'tool': 'sample', 'declaration': spec.declaration(), 'arguments': {'value': 1}})
    store.claim(run, 's', 'owner')
    with pytest.raises(StepConflict):
        store.finish(run, 's', 'owner', 'forged', {'status': 'ok'})
    assert store.inspect(run, 'owner')['events'][-1]['kind'] == 'step_started'
    with pytest.raises(StepConflict):
        store.complete(run, 'owner')


@pytest.mark.parametrize('cut', ['prepared', 'before_write', 'after_write', 'finished'])
def test_process_death_around_real_simulated_after_sales_never_blindly_resubmits(tmp_path, cut):
    from datetime import datetime
    from pathlib import Path
    from zoneinfo import ZoneInfo
    from omnishop.agent.after_sales import AfterSales
    from omnishop.agent.tools import AccessContext, Orders
    from omnishop.agent.tool_specs import TOOL_REGISTRY

    root = Path(__file__).parents[1]
    fixture = json.loads((root / 'data/eval/order_boundary_cases_v1.json').read_text())
    orders = tmp_path / 'orders.jsonl'
    orders.write_text('\n'.join(json.dumps(row) for row in fixture['orders']))
    policy = root / 'configs/order_simulation_v3.json'
    backend_db, state_db = tmp_path / 'sales.sqlite', tmp_path / 'state.sqlite'
    access = AccessContext('CASE-A', datetime.fromisoformat(fixture['reference_at']), ZoneInfo('UTC'), True)
    service = AfterSales(Orders(orders), json.loads(policy.read_text()), backend_db)
    key = service.draft(access, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    assert service.confirm(access, key)
    store = StepStore(state_db)
    run = store.create_run('CASE-A', artifact='sales-fixture-v1')
    script = '''
import json, os, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from omnishop.agent.after_sales import AfterSales
from omnishop.agent.tools import AccessContext, Orders
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.runtime.step_store import StepStore
from omnishop.runtime.tool_registry import ToolRegistry
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.durable_tools import DurableTools
state, backend, orders, policy, reference, run, key, cut = sys.argv[1:]
store = StepStore(state)
spec = TOOL_REGISTRY.get('submit_after_sales')
access = AccessContext('CASE-A', datetime.fromisoformat(reference), ZoneInfo('UTC'), True)
sales = AfterSales(Orders(Path(orders)), json.loads(Path(policy).read_text()), backend)
def handler(args):
    if cut == 'before_write': os._exit(17)
    result = sales.submit(access, **args)
    if cut == 'after_write': os._exit(17)
    return {'status':'ok', 'data':result}
executor = ToolExecutor(ToolRegistry([spec]), {spec.name:handler})
engine = DurableTools(executor,store,artifact='sales-fixture-v1')
if cut == 'prepared':
    store.prepare(run,'submission','CASE-A',artifact='sales-fixture-v1',plan={'tool':spec.name,'declaration':spec.declaration(),'arguments':{'draft_id':key}})
    os._exit(17)
engine.execute(run,'submission',spec.name,{'draft_id':key},owner_id='CASE-A',order_read_granted=True)
os._exit(17)
'''
    child = subprocess.run([sys.executable, '-c', script, str(state_db), str(backend_db), str(orders), str(policy),
                            fixture['reference_at'], run, key, cut], cwd=root, capture_output=True, text=True, timeout=20)
    assert child.returncode == 17, child.stderr
    spec = TOOL_REGISTRY.get('submit_after_sales')
    called = []
    def handler(args):
        called.append(1)
        return {'status': 'ok', 'data': service.submit(access, **args)}
    restarted = DurableTools(ToolExecutor(ToolRegistry([spec]), {spec.name: handler}), StepStore(state_db), artifact='sales-fixture-v1')
    result = restarted.execute(run, 'submission', spec.name, {'draft_id': key}, owner_id='CASE-A', order_read_granted=True)
    if cut == 'prepared':
        assert result['step_state'] == 'finished' and called == [1]
    elif cut == 'finished':
        assert result['replayed'] is True and called == []
    else:
        assert result['result']['status'] == 'reconciliation_required' and called == []
    with sqlite3.connect(backend_db) as db:
        submitted = db.execute("SELECT count(*) FROM requests WHERE status='submitted'").fetchone()[0]
    assert submitted == (0 if cut == 'before_write' else 1)
    observed = service.lookup(access, key)
    assert observed['state'] == ('confirmed' if cut == 'before_write' else 'submitted')
    if cut == 'after_write':
        # Stopping a run never makes its unresolved receipt disposable.
        restarted.store.cancel(run, 'CASE-A')
        cutoff = '2099-01-01T00:00:00Z'
        preview = restarted.store.retention('CASE-A', cutoff, apply=True)
        assert preview['deleted'] == 0 and preview['unsettled_steps'] == 1
        trace = restarted.store.trace(run, 'CASE-A')
        assert trace['step_counts'] == {'running': 1}
        assert trace['events'][-1]['kind'] == 'run_cancelled'
        assert key not in json.dumps(trace)
        step = restarted.store.inspect(run, 'CASE-A')['steps'][0]
        receipt = {'status': 'ok', 'data': observed}
        restarted.store.reconcile(run, 'submission', 'CASE-A',
                                  expected_plan_sha256=sha256(canonical(step['plan']).encode()).hexdigest(),
                                  result=receipt, observation='Child process has exited; AfterSales.lookup returned submitted for the exact owned draft.')
        replay = restarted.execute(run, 'submission', spec.name, {'draft_id': key}, owner_id='CASE-A', order_read_granted=True)
        assert replay['replayed'] is True and replay['result'] == receipt and called == []
        recovered = restarted.store.trace(run, 'CASE-A')
        assert recovered['run_id_sha256'] == trace['run_id_sha256']
        assert recovered['events'][-1]['kind'] == 'step_reconciled'
        assert restarted.store.retention('CASE-A', cutoff, apply=True)['deleted'] == 1
        assert service.lookup(access, key)['request_id'] == key
        with sqlite3.connect(backend_db) as db:
            assert db.execute("SELECT count(*) FROM requests WHERE status='submitted'").fetchone()[0] == 1


def test_uncertain_result_is_not_replayed_as_a_resolved_receipt(tmp_path):
    engine, store, run = runtime(tmp_path, lambda args: {'status': 'write_outcome_unknown'}, spec=tool(write=True))
    assert execute(engine, run)['step_state'] == 'uncertain'
    assert execute(engine, run)['result']['status'] == 'reconciliation_required'


def test_host_reconciliation_binds_plan_and_invalidates_old_claim(tmp_path):
    engine, store, run = runtime(tmp_path, lambda args: {'status': 'ok'}, spec=tool(write=True))
    plan = {'tool': 'sample', 'declaration': tool(write=True).declaration(), 'arguments': {'value': 1}}
    store.prepare(run, 'step-1', 'owner', artifact=engine.artifact, plan=plan)
    claim = store.claim(run, 'step-1', 'owner')['claim']
    with pytest.raises(StepConflict):
        store.reconcile(run, 'step-1', 'owner', expected_plan_sha256='wrong', result={'status': 'ok'}, observation='Fixture lookup')
    store.reconcile(run, 'step-1', 'owner', expected_plan_sha256=sha256(canonical(plan).encode()).hexdigest(),
                    result={'status': 'ok'}, observation='Old worker stopped; fixture backend receipt checked.')
    with pytest.raises(StepConflict):
        store.finish(run, 'step-1', 'owner', claim, {'status': 'ok', 'data': 'stale worker'})
    assert execute(engine, run)['replayed'] is True
    store.complete(run, 'owner')
    assert store.inspect(run, 'owner')['state'] == 'completed'
