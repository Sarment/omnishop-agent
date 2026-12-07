from dataclasses import replace

import pytest

from omnishop.runtime.tool_executor import ToolExecutor
from omnishop.runtime.tool_registry import ToolRegistry, ToolSpec


def spec(**changes):
    base = ToolSpec('echo', '1.0.0', {'text': 'echo input'}, ('text',), 'public', 'read', True,
                    lambda args: isinstance(args.get('text'), str))
    return replace(base, **changes)


def invoke(executor, args=None, **access):
    return executor.invoke('echo', {'text': 'hello'} if args is None else args,
                           owner_id=access.get('owner_id'), order_read_granted=access.get('grant', False))


def test_non_shopping_handler_is_actually_called_without_agent_loop():
    runtime = ToolExecutor(ToolRegistry([spec()]), {'echo': lambda args: {'status': 'ok', 'data': args['text'].upper()}})
    assert invoke(runtime) == {'status': 'ok', 'data': 'HELLO'}


@pytest.mark.parametrize('args', [{}, {'text': 4}, {'text': 'hello', 'owner_id': 'victim'}, [], 'text'])
def test_invalid_payload_never_reaches_handler(args):
    calls = []
    runtime = ToolExecutor(ToolRegistry([spec()]), {'echo': lambda args: calls.append(args)})
    assert invoke(runtime, args)['status'] == 'invalid_arguments'
    assert calls == []


def test_unauthorized_call_does_not_even_run_validator():
    calls = []
    private = spec(access_scope='owned_orders', validator=lambda args: calls.append('validator'))
    runtime = ToolExecutor(ToolRegistry([private]), {'echo': lambda args: calls.append('handler')})
    assert invoke(runtime, owner_id='owner', grant=False)['status'] == 'forbidden'
    assert invoke(runtime, owner_id=None, grant=True)['status'] == 'forbidden'
    assert calls == []


def test_mutating_handler_cannot_change_callers_arguments_or_external_handler_mapping():
    def handler(args):
        args['text'] = 'mutated'
        return {'status': 'ok'}
    handlers = {'echo': handler}
    runtime = ToolExecutor(ToolRegistry([spec()]), handlers)
    handlers.clear()
    request = {'text': 'hello'}
    assert invoke(runtime, request)['status'] == 'ok'
    assert request == {'text': 'hello'}


@pytest.mark.parametrize('result', [None, [], {}, {'status': 1}, {'status': ''}])
def test_malformed_read_response_is_not_a_success(result):
    runtime = ToolExecutor(ToolRegistry([spec()]), {'echo': lambda args: result})
    assert invoke(runtime) == {'status': 'invalid_tool_result', 'retryable': False}


@pytest.mark.parametrize('failure', ['transport', 'malformed'])
def test_committed_write_with_unusable_receipt_is_unknown_and_called_once(failure):
    committed = []
    def handler(args):
        committed.append(args['text'])
        if failure == 'transport':
            raise TimeoutError('response lost after commit')
        return None
    runtime = ToolExecutor(ToolRegistry([spec(effect='write', retry_safe=False)]), {'echo': handler})
    result = invoke(runtime)
    assert result['status'] == 'write_outcome_unknown' and result['retryable'] is False
    assert committed == ['hello']
    assert result['evidence_refs'] == []


def test_retryable_read_response_does_not_trigger_unbudgeted_internal_retry():
    calls = []
    def handler(args):
        calls.append(args)
        return {'status': 'unavailable', 'retryable': True}
    runtime = ToolExecutor(ToolRegistry([spec()]), {'echo': handler})
    assert invoke(runtime)['retryable'] is True
    assert len(calls) == 1


def test_permission_error_from_backend_is_still_denied():
    def handler(args):
        raise PermissionError('owner no longer authorized')
    runtime = ToolExecutor(ToolRegistry([spec()]), {'echo': handler})
    assert invoke(runtime) == {'status': 'forbidden'}


@pytest.mark.parametrize('handlers', [{}, {'extra': lambda args: None}, {'echo': None}])
def test_registry_and_implementation_coverage_must_match(handlers):
    with pytest.raises(ValueError):
        ToolExecutor(ToolRegistry([spec()]), handlers)


def test_unknown_tool_never_uses_default_handler():
    runtime = ToolExecutor(ToolRegistry([spec()]), {'echo': lambda args: pytest.fail('Unexpected invocation')})
    assert runtime.invoke('unknown', {}, owner_id=None, order_read_granted=False)['status'] == 'invalid_arguments'


def test_truthy_validator_result_does_not_implicitly_authorize_execution():
    runtime = ToolExecutor(ToolRegistry([spec(validator=lambda args: 'yes')]),
                           {'echo': lambda args: pytest.fail('Invalid validation result')})
    assert invoke(runtime)['status'] == 'invalid_arguments'
