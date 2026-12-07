from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.tools import AccessContext, Orders


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def service(tmp_path):
    fixture = json.loads((ROOT / 'data/eval/order_boundary_cases_v1.json').read_text())
    policy = json.loads((ROOT / 'configs/order_simulation_v3.json').read_text())
    path = tmp_path / 'orders.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in fixture['orders']))
    context = AccessContext('CASE-A', datetime.fromisoformat(fixture['reference_at']), ZoneInfo('UTC'), True)
    return AfterSales(Orders(path), policy, tmp_path / 'requests.sqlite'), context, fixture


def test_all_existing_eligibility_boundaries_use_production_service(service):
    backend, context, fixture = service
    for case in fixture['cases']:
        if case['kind'] != 'eligibility':
            continue
        access = replace(context, user_id=case['user_id'], reference_at=datetime.fromisoformat(case.get('reference_at', fixture['reference_at'])))
        checked = backend.check(access, case['order_id'], case['line_no'], case['action'])
        assert checked['reason'] == case['expected']['reason'], case['id']


@pytest.mark.parametrize('recorded_status', ['none', 'refunded'])
def test_future_refund_is_not_visible_to_eligibility(service, recorded_status):
    backend, context, fixture = service
    order = next(item for item in fixture['orders'] if item['order_id'] == 'CASE-A-1')
    order['lines'][0].update(refund_amount_minor=500, after_sales_status=recorded_status,
                             refunded_at=(context.reference_at + timedelta(days=1)).isoformat())
    backend.orders.path.write_text(''.join(json.dumps(row) + '\n' for row in fixture['orders']))

    before = backend.check(context, 'CASE-A-1', 1, 'return')
    assert before['reason'] == 'eligible' and before['item_snapshot']['refund_amount_minor'] == 0
    later = replace(context, reference_at=context.reference_at + timedelta(days=1))
    after = backend.check(later, 'CASE-A-1', 1, 'return')
    assert after['reason'] == 'existing_after_sales' and after['item_snapshot']['refund_amount_minor'] == 500


def test_draft_requires_host_confirmation_and_retry_is_idempotent(service):
    backend, context, _ = service
    draft = backend.draft(context, 'CASE-A-1', 1, 'return', 'The color does not suit my room.')
    key = draft['draft_id']
    assert backend.submit(context, key)['state'] == 'confirmation_required'
    assert backend.confirm(replace(context, user_id='CASE-B'), key) is False
    assert backend.submit(replace(context, user_id='CASE-B'), key)['state'] == 'not_found'
    assert backend.confirm(context, key)
    other_draft = backend.draft(context, 'CASE-A-1', 1, 'return', 'Different reason.')
    assert backend.confirm(context, other_draft['draft_id'])
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: backend.submit(context, key), range(2)))
    assert all(row['state'] == 'submitted' for row in results)
    assert sum(row['idempotent_replay'] for row in results) == 1
    restarted = AfterSales(backend.orders, backend.policy, backend.database)
    assert restarted.submit(context, key)['idempotent_replay']
    assert backend.submit(context, other_draft['draft_id'])['state'] == 'recheck_required'
    assert backend.check(context, 'CASE-A-1', 1, 'return')['reason'] == 'existing_after_sales'


def test_bound_submit_rechecks_the_approved_payload_in_the_write_transaction(service):
    backend, context, _ = service
    first = backend.draft(context, 'CASE-A-1', 1, 'return', 'Original reason.')
    key, approved = first['draft_id'], first['payload_sha256']
    assert backend.confirm(context, key, expected_payload_sha256=approved)
    altered = first['draft'] | {'reason': 'Different reason.'}
    with sqlite3.connect(backend.database) as db:
        db.execute('UPDATE requests SET payload=? WHERE id=?', (json.dumps(altered), key))
    assert backend.submit(context, key, expected_payload_sha256=approved) == {
        'state': 'recheck_required', 'reason': 'draft_changed', 'simulation': True}
    assert backend.lookup(context, key)['state'] == 'confirmed'


def test_stale_confirmation_and_access_denial(service):
    backend, context, _ = service
    early = replace(context, reference_at=context.reference_at - timedelta(days=1))
    key = backend.draft(early, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    now = datetime.fromisoformat('2030-01-01T12:00:00+00:00')
    backend.clock = lambda: now
    assert backend.confirm(early, key)
    now += timedelta(minutes=16)
    result = backend.submit(early, key)  # Frozen order snapshot cannot freeze expiry.
    assert result['state'] == 'recheck_required'
    assert result['reason'] == 'confirmation_expired'
    assert backend.confirm(early, key)  # Explicit host reconfirmation renews the same draft.
    assert backend.submit(early, key)['state'] == 'submitted'
    with pytest.raises(PermissionError):
        backend.check(replace(early, allow_order_reads=False), 'CASE-A-1', 1, 'return')
    with pytest.raises(ValueError):
        backend.draft(early, 'CASE-A-1', 1, 'return', '')


@pytest.mark.parametrize('seconds,expected', [
    (899, 'submitted'), (900, 'confirmation_expired'),
    (901, 'confirmation_expired'), (-1, 'confirmation_not_yet_valid'),
])
def test_confirmation_wall_clock_boundaries(service, seconds, expected):
    backend, context, _ = service
    now = datetime.fromisoformat('2030-01-01T12:00:00+00:00')
    backend.clock = lambda: now
    key = backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    assert backend.confirm(context, key)
    now += timedelta(seconds=seconds)
    restarted = AfterSales(backend.orders, backend.policy, backend.database, clock=lambda: now)
    result = restarted.submit(context, key)
    assert (result['state'] if result['state'] == 'submitted' else result['reason']) == expected


def test_snapshot_advance_does_not_expire_fresh_confirmation(service):
    backend, context, _ = service
    # CASE-A-1 is exactly at the return deadline in the original snapshot.
    # Move inside the window so advancing the snapshot does not invalidate eligibility.
    context = replace(context, reference_at=context.reference_at - timedelta(days=1))
    now = datetime.fromisoformat('2030-01-01T12:00:00+00:00')
    backend.clock = lambda: now
    key = backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    assert backend.confirm(context, key)
    assert backend.submit(replace(context, reference_at=context.reference_at + timedelta(minutes=16)), key)['state'] == 'submitted'


def test_confirmation_default_uses_wall_clock_and_rejects_naive_clock(service):
    import sqlite3
    from datetime import timezone
    backend, context, _ = service
    key = backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    before = datetime.now(timezone.utc)
    assert backend.confirm(context, key)
    after = datetime.now(timezone.utc)
    with sqlite3.connect(backend.database) as db:
        confirmed = datetime.fromisoformat(db.execute('SELECT confirmed_at FROM requests WHERE id=?', (key,)).fetchone()[0])
    assert before <= confirmed <= after
    backend.clock = lambda: datetime(2030, 1, 1)
    with pytest.raises(ValueError, match='timezone aware'):
        backend.confirm(context, key)


def test_lookup_is_owned_read_only_and_cannot_renew_confirmation(service):
    backend, context, _ = service
    now = datetime.fromisoformat('2030-01-01T12:00:00+00:00')
    backend.clock = lambda: now
    key = backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    assert backend.lookup(context, key)['state'] == 'draft'
    assert backend.lookup(replace(context, user_id='CASE-B'), key)['state'] == 'not_found'
    assert backend.confirm(context, key)
    first = backend.lookup(context, key)
    assert first['confirmation_valid'] is True
    now += timedelta(minutes=16)
    later = backend.lookup(context, key)
    assert later['confirmation_valid'] is False
    assert later['confirmed_at'] == first['confirmed_at']
    assert later['state'] == 'confirmed'
    with pytest.raises(PermissionError):
        backend.lookup(replace(context, allow_order_reads=False), key)


def test_committed_timeout_can_be_reconciled_by_status_without_resubmitting(service, monkeypatch):
    from types import SimpleNamespace
    from omnishop.agent.harness import Agent
    backend, context, _ = service
    key = backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    assert backend.confirm(context, key)
    original, calls = backend.submit, []

    def lost_response(*args, **kwargs):
        calls.append(1)
        original(*args, **kwargs)
        raise TimeoutError('Response lost after commit')

    monkeypatch.setattr(backend, 'submit', lost_response)
    agent = Agent(SimpleNamespace(paths={}), backend.orders, context, after_sales=backend)
    assert agent._execute('submit_after_sales', {'draft_id': key})['status'] == 'write_outcome_unknown'
    checked = agent._execute('get_after_sales_request', {'draft_id': key})
    assert checked['status'] == 'ok' and checked['data']['state'] == 'submitted'
    assert checked['data']['simulation'] is True
    assert len(calls) == 1
    assert agent._execute('get_after_sales_request', {'draft_id': 'missing'})['status'] == 'no_match'


def test_log_failure_after_committed_submission_does_not_turn_it_into_failed_write(service):
    from types import SimpleNamespace
    import sqlite3
    from omnishop.agent.harness import Agent
    backend, context, _ = service
    key = backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    assert backend.confirm(context, key)

    class Model:
        def __init__(self):
            self.actions = iter([
                {'action': 'tool', 'name': 'submit_after_sales', 'arguments': {'draft_id': key}},
                {'action': 'reply', 'status': 'ok', 'text': 'The simulated request was submitted.',
                 'citations': [f'after_sales:{key}']},
            ])

        def decide(self, *args):
            return next(self.actions)

    class BrokenWriter:
        def append(self, *args, **kwargs):
            raise sqlite3.OperationalError('logging database unavailable')

    agent = Agent(SimpleNamespace(paths={}), backend.orders, context, Model(), after_sales=backend, run_records=BrokenWriter())
    result = agent.run_turn('Submit the confirmed request.')
    assert result.status == 'ok'
    assert result.diagnostics['recording_status'] == 'failed'
    assert backend.lookup(context, key)['state'] == 'submitted'
    with sqlite3.connect(backend.database) as db:
        assert db.execute("SELECT count(*) FROM requests WHERE status='submitted'").fetchone()[0] == 1


@pytest.mark.parametrize('seconds,waiting,valid', [(0, 'confirmation_available', True),
    (899, 'confirmation_available', True), (900, 'confirmation_expired', False),
    (-1, 'confirmation_not_yet_valid', False)])
def test_wait_list_reopens_persistent_confirmation_and_never_renews_it(service, seconds, waiting, valid):
    backend, context, _ = service
    now = datetime.fromisoformat('2030-01-01T12:00:00+00:00')
    backend.clock = lambda: now
    key = backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    assert backend.confirm(context, key)
    original = backend.lookup(context, key)
    later = now + timedelta(seconds=seconds)
    reopened = AfterSales(backend.orders, backend.policy, backend.database, clock=lambda: later)
    page = reopened.list_requests(context)
    assert page['pagination']['total_matches'] == 1
    row = page['requests'][0]
    assert row['request_id'] == key and row['waiting_state'] == waiting
    assert row['confirmation_valid'] is valid
    assert row['confirmed_at'] == original['confirmed_at']
    assert row['confirmation_expires_at'] == '2030-01-01T12:15:00+00:00'
    assert row['submission_requires_eligibility_recheck'] is True
    assert reopened.lookup(context, key)['state'] == 'confirmed'


def test_wait_list_preserves_alternative_drafts_and_paginates_then_excludes_submitted_line(service):
    backend, context, _ = service
    keys = [backend.draft(context, 'CASE-A-1', 1, 'return', f'User reason {index}')['draft_id'] for index in range(4)]
    summary = backend.waiting_summary(context)
    assert summary['total_pending_drafts'] == summary['draft_count'] == 4
    first = backend.list_requests(context, limit=3)
    second = backend.list_requests(context, offset=first['pagination']['next_offset'], limit=3)
    assert [item['request_id'] for item in first['requests'] + second['requests']] == keys
    assert all(item['waiting_state'] == 'awaiting_confirmation' for item in first['requests'])
    assert second['pagination']['next_offset'] is None
    assert backend.list_requests(context, offset=100)['requests'] == []
    assert backend.confirm(context, keys[1])
    assert backend.submit(context, keys[1])['state'] == 'submitted'
    assert backend.list_requests(context)['requests'] == []
    assert backend.waiting_summary(context)['total_pending_drafts'] == 0
    assert backend.lookup(context, keys[0])['state'] == 'draft'  # Listing did not delete an alternative.
    assert backend.lookup(context, keys[1])['state'] == 'submitted'


def test_wait_reads_enforce_grant_without_scanning_order_file_and_do_not_leak_other_owners(service, monkeypatch):
    backend, context, _ = service
    backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')
    monkeypatch.setattr(backend.orders, 'search_orders', lambda *args: pytest.fail('Read the request DB, not every order'))
    assert backend.list_requests(context)['pagination']['total_matches'] == 1
    assert backend.waiting_summary(context)['total_pending_drafts'] == 1
    other = replace(context, user_id='CASE-B')
    assert backend.list_requests(other)['requests'] == []
    assert backend.waiting_summary(other)['total_pending_drafts'] == 0
    for change in [{'allow_order_reads': False}, {'allow_order_reads': 1}, {'user_id': None}, {'user_id': ''}]:
        with pytest.raises(PermissionError):
            backend.list_requests(replace(context, **change))
        with pytest.raises(PermissionError):
            backend.waiting_summary(replace(context, **change))


def test_new_simulated_backend_database_is_private_from_creation(service):
    backend, _, _ = service
    assert Path(backend.database).stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize('arguments', [{'offset': -1}, {'offset': True}, {'limit': 0}, {'limit': 6}, {'limit': 1.5}])
def test_wait_list_rejects_invalid_pagination(service, arguments):
    backend, context, _ = service
    with pytest.raises(ValueError):
        backend.list_requests(context, **arguments)


def test_fresh_agent_can_discover_waits_without_old_history_and_needs_real_host_confirmation(service):
    from types import SimpleNamespace
    from omnishop.agent.harness import Agent
    backend, context, _ = service
    key = backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')['draft_id']
    class Model:
        def __init__(self):
            self.calls = 0
        def decide(self, policy, messages):
            self.calls += 1
            if self.calls == 1:
                assert any(message.get('name') == 'host_after_sales_waits' for message in messages)
                return {'action': 'tool', 'name': 'list_after_sales_requests', 'arguments': {}}
            result = json.loads(messages[-1]['content'])
            assert result['data']['requests'][0]['request_id'] == key
            assert result['data']['requests'][0]['waiting_state'] == 'awaiting_confirmation'
            return {'action': 'reply', 'status': 'clarification_needed',
                    'text': 'Please review and confirm the exact simulated draft in the trusted host.', 'citations': []}
    reopened = AfterSales(backend.orders, backend.policy, backend.database)
    instance = Agent(SimpleNamespace(paths={}), reopened.orders, context, Model(), after_sales=reopened)
    assert instance.history == []
    reply = instance.run_turn('Continue my return, I approve it here in chat.')
    assert reply.status == 'clarification_needed'
    assert reply.diagnostics['after_sales_waits']['total_pending_drafts'] == 1
    assert instance.history[-1]['contains_private_context'] is True
    assert backend.submit(context, key)['state'] == 'confirmation_required'


def test_wait_inventory_failure_stops_model_and_revocation_skips_private_inventory(service, monkeypatch):
    from types import SimpleNamespace
    from omnishop.agent.harness import Agent
    backend, context, _ = service
    class Model:
        def decide(self, *args):
            return {'action': 'reply', 'status': 'conversation', 'text': 'Public reply.', 'citations': []}
    instance = Agent(SimpleNamespace(paths={}), backend.orders, context, Model(), after_sales=backend)
    def fail(context):
        raise OSError('Inventory unavailable')
    monkeypatch.setattr(backend, 'waiting_summary', fail)
    assert instance.run_turn('Continue.').diagnostics['reason'] == 'after_sales_wait_inventory_unavailable'
    instance._access = replace(context, allow_order_reads=False)
    monkeypatch.setattr(backend, 'waiting_summary', lambda context: pytest.fail('No private read'))
    assert instance.run_turn('Public query.').status == 'conversation'


@pytest.mark.parametrize('grant', [1, 'yes', None])
def test_truthy_nonboolean_grant_cannot_keep_private_history_or_touch_wait_backend(service, grant):
    from types import SimpleNamespace
    from omnishop.agent.harness import Agent
    backend, context, _ = service
    backend.draft(context, 'CASE-A-1', 1, 'return', 'Wrong color.')
    class Model:
        def decide(self, policy, messages):
            return {'action': 'reply', 'status': 'conversation', 'text': 'Acknowledged.', 'citations': []}
    instance = Agent(SimpleNamespace(paths={}), backend.orders, context, Model(), after_sales=backend)
    assert instance.run_turn('Continue.').status == 'conversation'
    assert instance.history[-1]['contains_private_context'] is True
    instance._access = replace(context, allow_order_reads=grant)
    class NoTouch:
        def __getattr__(self, name):
            pytest.fail('Revoked permission must be checked before accessing the backend')
    instance.after_sales = NoTouch()
    result = instance.run_turn('Public only.')
    assert result.status == 'conversation'
    assert result.diagnostics['history_reset_reason'] == 'private_history_permission_revoked'
    assert 'host_after_sales_waits' not in str(instance.initial_messages)
