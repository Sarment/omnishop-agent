from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.harness import Agent
from omnishop.agent.run_records import RunRecords, value_hash
from omnishop.agent.tools import AccessContext


MARKER = 'PRIVATE_PURCHASE_MARKER'


class Model:
    def __init__(self):
        self.requests = []

    def decide(self, policy, messages):
        self.requests.append((policy, deepcopy(messages)))
        return {'action': 'reply', 'status': 'conversation', 'text': 'Please restate what you need.', 'citations': []}


def agent(grant=True, owner='owner'):
    return Agent(SimpleNamespace(paths={}), SimpleNamespace(),
                 AccessContext(owner, datetime(2026, 11, 17, tzinfo=timezone.utc), ZoneInfo('UTC'), grant), Model())


def seed_private(instance, tool='get_order_details'):
    instance._remember_turn([
        {'role': 'user', 'content': 'Show my purchase.'},
        {'role': 'tool', 'name': tool, 'content': json.dumps({'status': 'ok', 'data': {'value': MARKER}})},
        {'role': 'assistant', 'content': f'Your purchase was {MARKER}.'}], {'order:OWN:1'})


@pytest.mark.parametrize('tool', ['search_orders', 'get_order_details', 'analyze_orders',
    'check_after_sales', 'draft_after_sales', 'submit_after_sales', 'get_after_sales_request'])
def test_revocation_removes_private_and_derived_messages_before_model_call(tool):
    instance = agent()
    seed_private(instance, tool)
    instance._remember_turn([{'role': 'user', 'content': f'Compare it with {MARKER}.'},
                             {'role': 'assistant', 'content': 'Earlier purchase details repeated.'}], [])
    instance._access = replace(instance.access, allow_order_reads=False)
    result = instance.run_turn('Continue shopping.')
    assert result.diagnostics['history_reset_reason'] == 'private_history_permission_revoked'
    policy, messages = instance.model.requests[0]
    assert MARKER not in str(messages) and 'order:OWN:1' not in str(instance.history)
    assert messages == [{'role': 'user', 'content': 'Continue shopping.'}]
    assert 'private_history_permission_revoked' in policy
    assert instance.session_state['recent_order_ids'] == []


def test_private_dependency_survives_original_turn_falling_out_of_window():
    instance = agent()
    seed_private(instance)
    for _ in range(8):
        instance._remember_turn([{'role': 'user', 'content': f'Derived {MARKER}'}], [])
    assert all(not turn['refs'] for turn in instance.history)
    instance._access = replace(instance.access, allow_order_reads=False)
    instance.run_turn('Continue.')
    assert MARKER not in str(instance.model.requests)


def test_restored_history_with_revoked_grant_is_not_sent_or_relogged(tmp_path):
    original = agent()
    seed_private(original)
    turn = deepcopy(original.history[0])
    turn['refs'] = list(turn['refs'])
    records = RunRecords(tmp_path / 'records.sqlite', include_content=True, owner_id='owner')
    records.append('old-session', {'accepted_turn': turn, 'accepted_turn_recorded': True})
    resumed = agent(False)
    resumed.history = records.restore_session('old-session')
    resumed.run_records = records
    assert resumed.run_turn('Continue.').diagnostics['recording_status'] == 'saved'
    assert MARKER not in str(resumed.initial_messages)
    with __import__('sqlite3').connect(records.path) as db:
        new = db.execute('SELECT record FROM runs WHERE session=?', (resumed.session_id,)).fetchone()[0]
        old = db.execute('SELECT record FROM runs WHERE session=?', ('old-session',)).fetchone()[0]
    assert MARKER not in new and MARKER in old  # No unrequested disk deletion.


def test_public_history_is_preserved_when_only_order_grant_is_revoked():
    instance = agent()
    instance._remember_turn([{'role': 'user', 'content': 'Public catalog preference.'}], [])
    instance._access = replace(instance.access, allow_order_reads=False)
    result = instance.run_turn('Continue.')
    assert 'history_reset_reason' not in result.diagnostics
    assert 'Public catalog preference.' in str(instance.model.requests)


def test_account_switch_discards_previous_account_context_even_if_both_are_authorized():
    instance = agent()
    seed_private(instance)
    instance._access = replace(instance.access, user_id='other')
    assert instance.run_turn('Continue.').diagnostics['history_reset_reason'] == 'history_identity_changed'
    assert MARKER not in str(instance.model.requests)


def test_imported_owner_binding_is_checked_before_model_call():
    instance = agent(owner='other')
    seed_private(instance)
    instance.history[0]['history_owner_hash'] = value_hash('owner')
    assert instance.run_turn('Continue.').diagnostics['history_reset_reason'] == 'history_identity_changed'
    assert MARKER not in str(instance.model.requests)


def test_summary_access_alone_does_not_reexpose_private_history_after_revocation():
    instance = agent()
    seed_private(instance, 'search_orders')
    instance._access = replace(instance.access, allow_order_reads=False)
    assert instance.session_state['recent_order_ids'] == []
    assert instance.history == []


def test_legacy_restore_propagates_private_dependency_before_slicing_to_six_turns(tmp_path):
    records = RunRecords(tmp_path / 'legacy.sqlite', include_content=True, owner_id='owner')
    for index in range(9):
        messages = [{'role': 'user', 'content': f'Follow-up {MARKER}'}]
        if index == 0:
            messages.append({'role': 'tool', 'name': 'get_order_details',
                             'content': json.dumps({'status': 'ok', 'data': {'value': MARKER}})})
        records.append('legacy', {'accepted_turn': {'messages': messages, 'refs': []}})
    resumed = agent(False)
    resumed.history = records.restore_session('legacy')
    assert len(resumed.history) == 6
    assert all(turn['contains_private_context'] is True for turn in resumed.history)
    resumed.run_turn('Continue.')
    assert MARKER not in str(resumed.model.requests)
