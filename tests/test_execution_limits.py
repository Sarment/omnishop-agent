from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from urllib.error import HTTPError
from zoneinfo import ZoneInfo

import pytest

from email.message import Message
import random

from omnishop.agent.execution import ExecutionLimits, transient_error
from omnishop.runtime.execution import retry_delay_seconds
from omnishop.agent.harness import Agent
from omnishop.agent.model import FINAL_REPLY_POLICY
from omnishop.agent.run_records import verify_recorded_requests
from omnishop.agent.tools import AccessContext


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Model:
    def __init__(self, *actions, tokens=0):
        self.actions, self.calls, self.tokens = iter(actions), 0, tokens
        self.last_request, self.usage = {}, {'requests': 0}

    def decide(self, policy, messages):
        self.calls += 1
        self.usage['requests'] += 1
        self.last_request = {}
        action = next(self.actions)
        if isinstance(action, Exception):
            raise action
        self.last_request = {'prompt_tokens': self.tokens, 'completion_tokens': 0}
        return action() if callable(action) else action


def response():
    return {'action': 'reply', 'status': 'conversation', 'text': 'Understood.', 'citations': []}


def read():
    return {'action': 'tool', 'name': 'get_products', 'arguments': {'references': ['B000000001']}}


@pytest.fixture
def create():
    def build(model, limits=None, clock=None, fail_read=False, backend=None):
        class Catalog:
            paths = {}
            calls = 0

            def get_products(self, refs):
                self.calls += 1
                if fail_read and self.calls == 1:
                    raise TimeoutError('temporary read failure')
                return {'B000000001': {'parent_asin': 'B000000001', 'title': 'Observed item',
                                      'price': 10, 'currency': 'USD', 'category_path': ['Cases']}}

        access = AccessContext('owner', datetime.fromisoformat('2026-11-06T17:00:00+00:00'), ZoneInfo('UTC'), True)
        return Agent(Catalog(), SimpleNamespace(), access, model, limits=limits, clock=clock, after_sales=backend)
    return build


def test_transient_model_failure_retries_but_invalid_response_does_not(create):
    model = Model(TimeoutError(), response())
    agent = create(model)
    assert agent.run_turn('hello').status == 'conversation'
    assert model.calls == 2
    assert [event['status'] for event in agent.execution_events if event['kind'] == 'model'] == ['error', 'ok']
    bad = Model(ValueError('invalid JSON'), response())
    assert create(bad).run_turn('hello').status == 'model_error'
    assert bad.calls == 1


def test_model_request_and_input_limits_stop_before_an_extra_call(create):
    model = Model(read(), response())
    result = create(model, ExecutionLimits(max_model_calls=1)).run_turn('read the item')
    assert result.status == 'budget_exhausted'
    assert result.diagnostics['reason'] == 'model_call_limit'
    assert model.calls == 1
    model = Model(response())
    result = create(model, ExecutionLimits(max_message_bytes=10)).run_turn('hello')
    assert result.diagnostics['reason'] == 'model_input_bytes'
    assert model.calls == 0


def test_read_retry_consumes_tool_budget_and_never_retries_a_write(create):
    model = Model(read(), response())
    agent = create(model, fail_read=True)
    result = agent.run_turn('read the item')
    assert result.status == 'conversation'
    assert agent.catalog.calls == result.diagnostics['budget']['tool_execution_attempts'] == 2
    model = Model(read(), response())
    agent = create(model, ExecutionLimits(max_tool_calls=1), fail_read=True)
    result = agent.run_turn('read the item')
    assert result.diagnostics['reason'] == 'tool_call_limit'
    assert agent.catalog.calls == 1


def test_committed_write_followed_by_timeout_is_unknown_and_not_repeated(create):
    class Backend:
        calls = 0

        def submit(self, context, draft_id):
            self.calls += 1  # Represents an already-committed local/remote action.
            raise TimeoutError('The reply was lost after committing')

    backend = Backend()
    model = Model({'action': 'tool', 'name': 'submit_after_sales', 'arguments': {'draft_id': 'draft'}}, response())
    agent = create(model, backend=backend)
    assert agent.run_turn('Submit the confirmed request').status == 'conversation'
    assert backend.calls == 1
    attempts = [event for event in agent.execution_events if event['kind'] == 'tool_attempt']
    assert attempts[0]['result']['status'] == 'write_outcome_unknown'
    assert attempts[0]['result']['retryable'] is False
    assert 'write_outcome_unknown' in str(agent.history)


def test_committed_action_is_retained_when_final_model_fails(create):
    class Backend:
        def submit(self, context, draft_id):
            return {'state': 'submitted', 'request_id': 'REQUEST'}

    model = Model({'action': 'tool', 'name': 'submit_after_sales', 'arguments': {'draft_id': 'draft'}}, ValueError())
    agent = create(model, backend=Backend())
    assert agent.run_turn('Submit').status == 'model_error'
    assert 'submitted' in str(agent.history)
    assert 'after_sales:REQUEST' in agent.history[-1]['refs']


def test_deadline_blocks_tool_selected_by_a_late_model_response(create):
    clock = Clock()

    def late():
        clock.now = 2
        return read()

    model = Model(late)
    agent = create(model, ExecutionLimits(max_seconds=1), clock=clock)
    result = agent.run_turn('read')
    assert result.diagnostics['reason'] == 'turn_deadline'
    assert agent.catalog.calls == 0


def test_reported_tokens_stop_future_work_but_are_not_a_prepaid_cap(create):
    model = Model(read(), response(), tokens=25)
    agent = create(model, ExecutionLimits(max_reported_tokens=20))
    result = agent.run_turn('read')
    assert result.diagnostics['reason'] == 'reported_token_limit'
    assert result.diagnostics['budget']['reported_tokens'] == 25
    assert result.diagnostics['budget']['token_limit_semantics'] == 'observed_usage_not_prepaid_cost_cap'
    assert model.calls == 1 and agent.catalog.calls == 0


def test_default_reports_tokens_and_reserves_last_tool_step_for_reply(create):
    class ReplyOnLimit(Model):
        def decide(self, policy, messages):
            action = super().decide(policy, messages)
            if self.calls == 1:
                assert not policy.startswith(FINAL_REPLY_POLICY)
                return action
            return action if policy.startswith(FINAL_REPLY_POLICY) else read()

    model = ReplyOnLimit(read(), response(), tokens=31_000)
    agent = create(model, ExecutionLimits(max_tool_calls=1))
    result = agent.run_turn('Read the item.')
    assert result.status == 'conversation' and result.text == 'Understood.'
    assert model.calls == 2 and agent.catalog.calls == 1
    assert result.diagnostics['budget']['reported_tokens'] == 62_000
    assert result.diagnostics['budget']['token_limit_semantics'] == 'accounting_only'
    events = [event for event in agent.execution_events if event['kind'] == 'model']
    assert [event.get('reply_only', False) for event in events] == [False, True]
    assert verify_recorded_requests({'recording_mode': 'content_with_secret_redaction',
                                     'effective_policy': agent.effective_policy,
                                     'initial_messages': agent.initial_messages,
                                     'execution_events': agent.execution_events})['model_requests'] == 2


def test_correction_uses_the_same_model_call_budget(create):
    bad_status = response() | {'status': 'no_match', 'citations': ['silver:B000000001:title']}
    model = Model(read(), bad_status)
    agent = create(model, ExecutionLimits(max_model_calls=2))
    result = agent.run_turn('Read the item.')
    assert result.status == 'budget_exhausted' and result.diagnostics['reason'] == 'model_call_limit'
    assert model.calls == 2 and agent.catalog.calls == 1


def test_already_returned_answer_is_validated_when_it_crosses_token_limit(create):
    model = Model(read(), response(), tokens=12)
    agent = create(model, ExecutionLimits(max_reported_tokens=20))
    result = agent.run_turn('Read the item.')
    assert result.status == 'conversation' and result.text == 'Understood.'
    assert result.diagnostics['budget']['reported_tokens'] == 24
    assert model.calls == 2 and agent.catalog.calls == 1

    forged = response() | {'status': 'ok', 'citations': ['invented']}
    model = Model(forged, tokens=25)
    result = create(model, ExecutionLimits(max_reported_tokens=20)).run_turn('Read the item.')
    assert result.status == 'invalid_model_decision' and model.calls == 1


def test_empty_reply_metadata_is_removed_only_from_read_tool_actions(create):
    malformed = read() | {'citations': []}
    model = Model(malformed, response())
    agent = create(model)
    assert agent.run_turn('Read the item.').status == 'conversation'
    assert agent.catalog.calls == 1 and agent.execution_events[0]['raw_decision'] == malformed
    assert agent.execution_events[0]['decision'] == read()

    write = {'action': 'tool', 'name': 'submit_after_sales', 'arguments': {'draft_id': 'draft'}, 'citations': []}
    agent = create(Model(write))
    result = agent.run_turn('Submit the request.')
    assert result.status == 'invalid_model_decision' and result.trace == []


def test_http_transient_classification_and_retry_backoff():
    assert transient_error(HTTPError('https://example.invalid', 503, '', None, None))
    assert transient_error(HTTPError('https://example.invalid', 429, '', None, None))
    assert not transient_error(HTTPError('https://example.invalid', 401, '', None, None))
    assert not transient_error(HTTPError('https://example.invalid', 400, '', None, None))

    headers = Message()
    headers['Retry-After'] = '3.5'
    rate_limited = HTTPError('https://example.invalid', 429, '', headers, None)
    assert retry_delay_seconds(0, error=rate_limited, remaining=10.0) == 3.5
    assert retry_delay_seconds(0, error=rate_limited, remaining=4.0) == 2.0
    assert retry_delay_seconds(0, error=rate_limited, remaining=0.0) == 0.0

    rng = random.Random(42)
    d0 = retry_delay_seconds(0, base=0.5, cap=8.0, rng=rng)
    d1 = retry_delay_seconds(1, base=0.5, cap=8.0, rng=rng)
    d5 = retry_delay_seconds(5, base=0.5, cap=8.0, rng=rng)
    assert 0.25 <= d0 <= 0.5
    assert 0.5 <= d1 <= 1.0
    assert 4.0 <= d5 <= 8.0

    for values in ({'max_model_calls': True}, {'max_model_calls': 0}, {'max_seconds': float('inf')}):
        with pytest.raises(ValueError):
            ExecutionLimits(**values)


def test_session_turns_are_serialized_instead_of_mixing_budgets_or_history(create):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    entered, release, second_started, second_entered = (Event() for _ in range(4))

    def first():
        entered.set()
        assert release.wait(2)
        return response()

    def second():
        second_entered.set()
        return response()

    agent = create(Model(first, second))

    def next_turn():
        second_started.set()
        return agent.run_turn('second')

    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(agent.run_turn, 'first')
        assert entered.wait(1)
        two = pool.submit(next_turn)
        assert second_started.wait(1)
        assert not second_entered.wait(0.05)
        release.set()
        assert one.result().status == two.result().status == 'conversation'
    assert [turn['messages'][0]['content'] for turn in agent.history] == ['first', 'second']
