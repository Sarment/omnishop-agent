from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
import sqlite3
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from omnishop.runtime.context import ContextTooLarge, select_history
from omnishop.runtime.execution import ExecutionLimits
from omnishop.agent.harness import Agent
from omnishop.agent.tools import AccessContext
from omnishop.agent.run_records import RunRecords, verify_recorded_requests


def turn(text, ref):
    return {'messages': [{'role': 'user', 'content': text},
                         {'role': 'assistant', 'content': 'Acknowledged.'}], 'refs': [ref]}


def test_exact_utf8_budget_keeps_complete_recent_turn_and_only_its_refs():
    history = [turn('old ' * 2000, 'old-ref'), turn('中文🙂 recent', 'recent-ref')]
    original = deepcopy(history)
    current = [{'role': 'user', 'content': '继续🙂'}]
    selected = select_history('policy', history, current, max_bytes=1000)
    assert selected.omitted_turns == 1
    assert selected.retained_turns == 1
    assert selected.messages == history[1]['messages']
    assert selected.evidence_refs == frozenset(['recent-ref'])
    payload = {'messages': [{'role': 'system', 'content': selected.policy}, *selected.messages, *current]}
    assert selected.request_bytes == len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
    assert select_history('policy', history, current, max_bytes=selected.request_bytes).omitted_turns == 1
    selected.messages[0]['content'] = 'mutated'
    assert history == original


def test_selection_is_contiguous_and_does_not_reintroduce_a_small_old_turn():
    history = [turn('tiny old', 'old'), turn('huge ' * 2000, 'middle'), turn('recent', 'recent')]
    result = select_history('policy', history, [], max_bytes=1000)
    assert result.omitted_turns == 2
    assert result.messages == history[-1]['messages']


def test_current_input_is_never_cropped():
    current = [{'role': 'user', 'content': 'important ' * 2000}]
    original = deepcopy(current)
    with pytest.raises(ContextTooLarge):
        select_history('policy', [], current, max_bytes=1000)
    assert current == original


def uncertain_turn():
    value = turn('submit request', 'write-ref')
    value['messages'].append({'role': 'tool', 'name': 'submit_after_sales',
        'content': json.dumps({'status': 'write_outcome_unknown', 'data': None, 'detail': 'x' * 3000})})
    return value


def test_uncertain_write_pins_its_whole_turn_and_subsequent_turns():
    history = [turn('old ' * 2000, 'old'), uncertain_turn(), turn('recent', 'recent')]
    selected = select_history('policy', history, [], max_bytes=5000)
    assert selected.omitted_turns == 1
    assert selected.messages == history[1]['messages'] + history[2]['messages']
    with pytest.raises(ContextTooLarge):
        select_history('policy', history, [], max_bytes=1000)


@pytest.mark.parametrize('limit', [0, -1, True, 10.5])
def test_invalid_budget_rejected(limit):
    with pytest.raises(ValueError):
        select_history('policy', [], [], max_bytes=limit)


class Model:
    def __init__(self, citations=()):
        self.requests = []
        self.citations = list(citations)

    def decide(self, policy, messages):
        self.requests.append((policy, deepcopy(messages)))
        return {'action': 'reply', 'status': 'ok' if self.citations else 'conversation',
                'text': 'Acknowledged.', 'citations': self.citations}


def agent(model, records=None):
    access = AccessContext('owner', datetime(2026, 11, 17, tzinfo=timezone.utc), ZoneInfo('UTC'), True)
    return Agent(SimpleNamespace(paths={}), SimpleNamespace(), access, model, run_records=records)


def prepared(model, records=None):
    value = agent(model, records)
    value.history = [turn('OLD_MARKER ' * 30000, 'old-ref'), turn('RECENT_MARKER', 'recent-ref')]
    return value


def test_actual_agent_selects_complete_history_and_record_hashes_match(tmp_path):
    records = RunRecords(tmp_path / 'runs.sqlite', include_content=True, owner_id='owner')
    model = Model()
    value = prepared(model, records)
    result = value.run_turn('Continue.')
    assert result.status == 'conversation'
    policy, messages = model.requests[0]
    assert 'OLD_MARKER' not in str(messages)
    assert 'RECENT_MARKER' in str(messages)
    assert '"omitted_accepted_turns": 1' in policy
    assert value.history[0]['messages'][0]['content'].startswith('OLD_MARKER')
    info = result.diagnostics['context']
    assert info['omitted_accepted_turns'] == 1 and info['retained_accepted_turns'] == 1
    size = len(json.dumps({'messages': [{'role': 'system', 'content': policy}, *messages]}, ensure_ascii=False).encode('utf-8'))
    assert info['initial_request_bytes'] == size
    with sqlite3.connect(records.path) as db:
        recorded = json.loads(db.execute('SELECT record FROM runs WHERE id=?', (value.last_run_id,)).fetchone()[0])
    assert verify_recorded_requests(recorded)['status'] == 'verified'


def test_actual_agent_cannot_cite_omitted_evidence():
    model = Model(['old-ref'])
    result = prepared(model).run_turn('Continue.')
    assert result.status == 'invalid_model_decision'
    assert 'OLD_MARKER' not in str(model.requests)


def test_actual_agent_can_cite_retained_evidence():
    assert prepared(Model(['recent-ref'])).run_turn('Continue.').status == 'ok'


def test_actual_agent_stops_before_model_when_uncertain_write_would_be_lost():
    probe = Model()
    assert agent(probe).run_turn('Continue.').status == 'conversation'
    policy, messages = probe.requests[0]
    baseline = len(json.dumps({'messages': [{'role': 'system', 'content': policy}, *messages]}, ensure_ascii=False).encode('utf-8'))
    model = Model()
    value = agent(model)
    value.history = [uncertain_turn()]
    value.limits = replace(ExecutionLimits(), max_message_bytes=baseline + 1000)
    result = value.run_turn('Continue.')
    assert result.status == 'budget_exhausted'
    assert model.requests == []
    assert 'write_outcome_unknown' in str(value.history)
