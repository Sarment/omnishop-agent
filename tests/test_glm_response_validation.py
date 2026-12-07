import io
import json

import pytest

from omnishop.agent.execution import ExecutionLimits, TurnBudget
from omnishop.agent.model import GLMDecisionModel


DECISION = {'action': 'reply', 'status': 'conversation', 'text': 'Hello.', 'citations': []}


def respond(monkeypatch, *, usage=None, content=None, finish='stop', raw=None):
    result = {'choices': [{'finish_reason': finish, 'message': {'content': content or json.dumps(DECISION)}}]}
    if usage is not None:
        result['usage'] = usage
    encoded = raw if raw is not None else json.dumps(result)
    monkeypatch.setattr('omnishop.agent.model.urlopen', lambda *args, **kwargs: io.StringIO(encoded))
    return GLMDecisionModel('fixture-key-no-network')


@pytest.mark.parametrize('usage', [None, [], {'prompt_tokens': True, 'completion_tokens': '20'},
                                 {'prompt_tokens': -1, 'completion_tokens': 1.5}])
def test_missing_or_invalid_usage_is_unknown_not_zero(monkeypatch, usage):
    model = respond(monkeypatch, usage=usage)
    assert model.decide('policy', []) == DECISION
    assert 'prompt_tokens' not in model.last_request
    assert 'completion_tokens' not in model.last_request
    assert set(model.last_request['missing_usage_fields']) == {'prompt_tokens', 'completion_tokens'}
    budget = TurnBudget(ExecutionLimits())
    budget.observe_usage(model.last_request)
    assert budget.summary()['calls_missing_usage'] == 1
    assert model.usage['requests_with_incomplete_usage'] == 1


def test_partially_reported_usage_counts_known_lower_bound(monkeypatch):
    model = respond(monkeypatch, usage={'prompt_tokens': 17})
    model.decide('policy', [])
    assert model.last_request['prompt_tokens'] == 17
    assert model.last_request['missing_usage_fields'] == ['completion_tokens']
    budget = TurnBudget(ExecutionLimits())
    budget.observe_usage(model.last_request)
    assert budget.summary()['reported_tokens'] == 17
    assert budget.summary()['calls_missing_usage'] == 1


@pytest.mark.parametrize('finish', ['length', 'content_filter', 'tool_calls', None])
def test_non_normal_finish_cannot_produce_an_executable_decision(monkeypatch, finish):
    model = respond(monkeypatch, finish=finish, usage={'prompt_tokens': 3, 'completion_tokens': 2})
    with pytest.raises(ValueError):
        model.decide('policy', [])
    assert model.last_request['prompt_tokens'] == 3
    assert model.last_request['finish_reason'] == finish


@pytest.mark.parametrize('content', [
    '{"action":"reply","action":"tool","name":"submit_after_sales","arguments":{"draft_id":"x"}}',
    '{"action":"tool","name":"search_catalog","arguments":{"budget_minor":10,"budget_minor":10000}}',
    '{"action":"tool","name":"search_catalog","arguments":{"budget_minor":NaN}}',
    '{"action":"tool","name":"search_catalog","arguments":{"budget_minor":Infinity}}',
])
def test_duplicate_decision_keys_and_nonstandard_json_are_rejected(monkeypatch, content):
    model = respond(monkeypatch, content=content)
    with pytest.raises(ValueError):
        model.decide('policy', [])


@pytest.mark.parametrize('raw', ['[]', 'null', '{"choices":[],"choices":[]}', '{"usage":NaN}'])
def test_malformed_outer_response_has_a_controlled_error(monkeypatch, raw):
    with pytest.raises(ValueError):
        respond(monkeypatch, raw=raw).decide('policy', [])


def test_cache_and_reasoning_usage_cannot_exceed_reported_totals(monkeypatch):
    model = respond(monkeypatch, usage={'prompt_tokens': 5, 'completion_tokens': 3,
                                      'prompt_tokens_details': {'cached_tokens': 50},
                                      'completion_tokens_details': {'reasoning_tokens': True}})
    model.decide('policy', [])
    assert 'cached_input_tokens' not in model.last_request
    assert 'reasoning_tokens' not in model.last_request
    assert model.usage['requests_with_incomplete_usage'] == 0


def test_network_failure_remains_an_unmetered_request(monkeypatch):
    def failed(*args, **kwargs):
        raise TimeoutError('fixture timeout')

    monkeypatch.setattr('omnishop.agent.model.urlopen', failed)
    model = GLMDecisionModel('fixture-key')
    with pytest.raises(TimeoutError):
        model.decide('policy', [])
    assert model.usage['requests'] == 1
    assert model.usage['requests_with_incomplete_usage'] == 1
