import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from omnishop.agent.run_records import RunRecords

ROOT = Path(__file__).resolve().parents[1]


def save(records, session):
    records.append(session, {'recorded_at': '2026-01-01T00:00:00+00:00',
                             'accepted_turn': {'messages': [{'role': 'user', 'content': 'private order fact'}],
                                               'refs': ['order:private:1']}})


def test_same_owner_can_restore_in_new_process_object_other_owner_cannot(tmp_path):
    path = tmp_path / 'records.sqlite'
    save(RunRecords(path, include_content=True, owner_id='A'), 'session')
    assert RunRecords(path, owner_id='A').restore_session('session')[0]['refs'] == ['order:private:1']
    for owner in ['B', None]:
        with pytest.raises(ValueError, match='owner'):
            RunRecords(path, owner_id=owner).restore_session('session')
    with pytest.raises(ValueError, match='owner'):
        save(RunRecords(path, include_content=True, owner_id='B'), 'session')


def test_legacy_database_migration_cannot_claim_unbound_history(tmp_path):
    path = tmp_path / 'legacy.sqlite'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE runs (id TEXT PRIMARY KEY, session TEXT NOT NULL, record TEXT NOT NULL)')
        db.execute('INSERT INTO runs VALUES (?, ?, ?)', ('run', 'session', '{}'))
    records = RunRecords(path, owner_id='A')
    with pytest.raises(ValueError, match='legacy'):
        records.restore_session('session')
    with pytest.raises(ValueError, match='owner'):
        save(records, 'session')
    assert records.delete_session('session') == 0


def test_account_scoped_delete_and_purge_preserve_other_accounts(tmp_path):
    path = tmp_path / 'records.sqlite'
    a, b = (RunRecords(path, include_content=True, owner_id=owner) for owner in ['A', 'B'])
    save(a, 'a'); save(b, 'b')
    assert a.delete_session('b') == 0
    assert a.purge_before('2026-02-01T00:00:00+00:00') == 1
    assert b.restore_session('b')


@pytest.mark.parametrize('operation,value', [('delete-session', 'a'), ('purge-before', '2026-02-01T00:00:00+00:00')])
def test_maintenance_cli_needs_no_catalog_policy_or_model(tmp_path, operation, value):
    path = tmp_path / 'records.sqlite'
    save(RunRecords(path, include_content=True, owner_id='A'), 'a')
    save(RunRecords(path, include_content=True, owner_id='B'), 'b')
    base = [sys.executable, '-m', 'omnishop.agent', '--run-records', str(path), '--demo-user', 'A',
            '--products-dir', str(tmp_path / 'missing'), '--policy', str(tmp_path / 'missing.json'),
            '--' + operation, value]
    result = subprocess.run(base, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['deleted'] == 1
    assert RunRecords(path, owner_id='B').restore_session('b')
    rejected = subprocess.run([*base, '--glm'], cwd=ROOT, capture_output=True, text=True)
    assert rejected.returncode == 2
    assert 'cannot mix' in rejected.stderr
