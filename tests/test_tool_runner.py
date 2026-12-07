from dataclasses import replace

import pytest

from omnishop.runtime.execution import ExecutionLimits, LimitExceeded, TurnBudget, service_deadline, service_timeout
from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.tool_registry import ToolRegistry, ToolSpec
from omnishop.runtime.tool_runner import ToolAttemptRunner


def setup(handler, *, write=False, private=False, clock=None, **limits):
    spec = ToolSpec('sample', '2.0.0', {}, (), 'owned_orders' if private else 'public',
                    'write' if write else 'read', not write, lambda args: args == {})
    executor = ToolExecutor(ToolRegistry([spec]), {'sample': handler})
    configured = ExecutionLimits(**limits)
    return ToolAttemptRunner(executor), configured, TurnBudget(configured, clock=clock)


def run(runner, limits, budget, *, events=None, access_provider=None):
    return runner.run('sample', {}, limits=limits, budget=budget,
                      access_provider=access_provider or (lambda: {'owner_id': 'owner', 'order_read_granted': True}),
                      on_attempt=None if events is None else events.append)


def test_transient_read_retries_with_shared_budget_and_versioned_events():
    calls = []
    def handler(args):
        calls.append(1)
        return {'status': 'unavailable', 'retryable': True} if len(calls) == 1 else {'status': 'ok'}
    runner, limits, budget = setup(handler)
    events = []
    assert run(runner, limits, budget, events=events)['status'] == 'ok'
    assert len(calls) == budget.tool_calls == 2
    assert [event['attempt'] for event in events] == [1, 2]
    assert all(event['tool_version'] == '2.0.0' for event in events)
    assert [(event['status'], event['retryable']) for event in events] == [('unavailable', True), ('ok', False)]
    assert all(event['invocation_ms'] >= 0 for event in events)


def test_retry_cannot_exceed_total_tool_budget():
    calls = []
    def handler(args):
        calls.append(1)
        return {'status': 'unavailable', 'retryable': True}
    runner, limits, budget = setup(handler, max_tool_calls=1)
    with pytest.raises(LimitExceeded) as error:
        run(runner, limits, budget)
    assert error.value.reason == 'tool_call_limit'
    assert len(calls) == 1


def test_time_used_by_first_attempt_prevents_second_handler_call():
    clock = [0.0]
    calls = []
    def handler(args):
        calls.append(1)
        clock[0] = 2.0
        return {'status': 'unavailable', 'retryable': True}
    runner, limits, budget = setup(handler, clock=lambda: clock[0], max_seconds=1)
    with pytest.raises(LimitExceeded) as error:
        run(runner, limits, budget)
    assert error.value.reason == 'turn_deadline' and len(calls) == 1


def test_revocation_between_read_attempts_is_observed_before_handler():
    granted, calls = [True], []
    def handler(args):
        calls.append(1)
        granted[0] = False
        return {'status': 'unavailable', 'retryable': True}
    runner, limits, budget = setup(handler, private=True)
    result = run(runner, limits, budget, access_provider=lambda: {'owner_id': 'owner', 'order_read_granted': granted[0]})
    assert result['status'] == 'forbidden'
    assert len(calls) == 1 and budget.tool_calls == 2  # The denied attempt still consumes admission budget.


def test_handler_retry_flag_cannot_override_write_policy():
    calls = []
    def handler(args):
        calls.append(1)
        return {'status': 'unavailable', 'retryable': True}
    runner, limits, budget = setup(handler, write=True, max_read_attempts=5)
    assert run(runner, limits, budget)['status'] == 'unavailable'
    assert len(calls) == budget.tool_calls == 1


def test_late_committed_write_receipt_is_not_discarded_by_post_call_budget_check():
    clock = [0.0]
    def handler(args):
        clock[0] = 2.0
        return {'status': 'ok', 'data': {'request_id': 'COMMITTED'}}
    runner, limits, budget = setup(handler, write=True, clock=lambda: clock[0], max_seconds=1)
    events = []
    result = run(runner, limits, budget, events=events)
    assert result['data']['request_id'] == 'COMMITTED'
    assert events[0]['result'] == result
    with pytest.raises(LimitExceeded):
        budget.before_model('policy', [])


def test_attempt_events_are_snapshots_not_aliases_of_mutated_results():
    runner, limits, budget = setup(lambda args: {'status': 'ok', 'data': {'items': [1]}})
    events = []
    result = run(runner, limits, budget, events=events)
    result['data']['items'].append(2)
    assert events[0]['result']['data']['items'] == [1]


@pytest.mark.parametrize('nested', [None, 100, 0.5])
def test_nested_transport_deadline_cannot_extend_parent(monkeypatch, nested):
    import omnishop.runtime.execution as module
    monkeypatch.setattr(module, 'monotonic', lambda: 100.0)
    with service_deadline(1):
        with service_deadline(nested):
            assert service_timeout(200) == min(1, nested if nested is not None else 1)
        assert service_timeout(200) == 1
    assert service_timeout(200) == 200


@pytest.mark.parametrize('duration', [-1, True, float('nan'), float('inf'), '1'])
def test_invalid_service_deadline_is_rejected(duration):
    with pytest.raises(ValueError):
        with service_deadline(duration):
            pytest.fail('Invalid deadline entered context')


def test_old_import_path_and_runtime_share_one_budget_and_deadline_context():
    from omnishop.agent import execution as old
    assert old.ExecutionLimits is ExecutionLimits and old.TurnBudget is TurnBudget
    with old.service_deadline(0):
        with pytest.raises(TimeoutError):
            service_timeout(100)
    assert old.service_timeout(100) == 100
