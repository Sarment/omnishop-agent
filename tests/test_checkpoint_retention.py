from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import monotonic, time

import pytest

from omnishop.agent.run_records import metadata_diagnostics
from omnishop.runtime.step_store import StepStore


BEFORE = '2026-01-02T00:00:00+00:00'
PAST = '2026-01-01T00:00:00+00:00'
LIMITS = {'max_model_calls': 3, 'max_reported_tokens': 100}


def run_with_turn(store, owner='owner'):
    return store.create_run(owner, artifact='artifact', input_sha256='a' * 64, model_limits=LIMITS)


def date_run(store, run, created, activity):
    with sqlite3.connect(store.path) as db:
        db.execute('UPDATE task_runs SET created_at=? WHERE id=?', (created, run))
        db.execute('UPDATE task_events SET recorded_at=? WHERE run_id=?', (activity, run))


def host_process(store, operation, *args, owner='owner'):
    return subprocess.run([sys.executable, '-m', 'omnishop.agent.checkpoint_control', operation,
                           '--database', store.path, '--demo-user', owner, *args],
                          capture_output=True, text=True, timeout=15)


def test_retention_cli_previews_and_respects_owner_and_last_event(tmp_path):
    store = StepStore(tmp_path / 'checkpoints.sqlite')
    marker = 'SYNTHETIC_CHECKPOINT_REPLY_PAYLOAD'
    old = run_with_turn(store)
    model_attempt = store.admit_model_attempt(old, 'owner', 'b' * 64)
    store.finish_model_attempt(old, 'owner', model_attempt, status='ok',
                               metadata={'prompt_tokens': 21, 'completion_tokens': 8})
    store.finish_turn(old, 'owner', {'status': 'ok', 'text': marker * 150})
    old_owner = run_with_turn(store, 'other')
    store.finish_turn(old_owner, 'other', {'status': 'ok', 'text': 'Retained owner'})
    near_cutoff = run_with_turn(store)
    store.finish_turn(near_cutoff, 'owner', {'status': 'ok', 'text': 'Recent receipt'})
    date_run(store, old, PAST, PAST)
    date_run(store, old_owner, PAST, PAST)
    date_run(store, near_cutoff, PAST, BEFORE)
    database = Path(store.path)
    assert marker.encode() in database.read_bytes()

    trace = host_process(store, 'trace', '--run-id', old, '--allow-order-reads')
    assert trace.returncode == 0, trace.stderr
    metadata = metadata_diagnostics({'checkpoint': {'run_id': old}})
    assert json.loads(trace.stdout)['run_id_sha256'] == metadata['checkpoint']['run_id_sha256']
    assert json.loads(trace.stdout)['model_accounting']['reported_tokens_lower_bound'] == 29
    assert marker not in trace.stdout and old not in trace.stdout
    assert host_process(store, 'trace', '--run-id', old, '--allow-order-reads', owner='other').returncode == 1

    preview = host_process(store, 'retention', '--before', BEFORE)
    assert preview.returncode == 0, preview.stderr
    assert json.loads(preview.stdout) == {
        'before': BEFORE, 'applied': False, 'eligible': 1, 'deleted': 0, 'recent': 1,
        'open': 0, 'unsettled_steps': 0, 'unsettled_model_attempts': 0, 'unfinished_turn': 0, 'unknown_time': 0,
    }
    assert marker.encode() in database.read_bytes()
    applied = host_process(store, 'retention', '--before', BEFORE, '--apply')
    assert applied.returncode == 0, applied.stderr
    assert json.loads(applied.stdout)['deleted'] == 1
    assert marker.encode() not in database.read_bytes()
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT 1 FROM task_events WHERE run_id=?', (old,)).fetchone() is None
        assert db.execute('PRAGMA foreign_key_check').fetchall() == []
    assert store.inspect(old_owner, 'other')['turn']['reply']['text'] == 'Retained owner'
    assert store.inspect(near_cutoff, 'owner')['turn']['reply']['text'] == 'Recent receipt'
    assert store.retention('owner', BEFORE, apply=True)['deleted'] == 0


def test_checkpoint_retention_reports_pinned_wal_pages(tmp_path):
    path = tmp_path / 'checkpoints.sqlite'
    store = StepStore(path)
    marker = 'SYNTHETIC_CHECKPOINT_IN_WAL'
    with closing(sqlite3.connect(path)) as writer, closing(sqlite3.connect(path)) as reader:
        assert writer.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        old = run_with_turn(store)
        store.finish_turn(old, 'owner', {'status': 'ok', 'text': marker * 150})
        date_run(store, old, PAST, PAST)
        reader.execute('BEGIN')
        assert reader.execute('SELECT count(*) FROM task_runs').fetchone() == (1,)
        assert 'storage_cleanup' not in store.retention('owner', BEFORE)
        first = store.retention('owner', BEFORE, apply=True)
        assert first['deleted'] == 1 and first['storage_cleanup'] == 'wal_checkpoint_pending'
        wal = path.with_suffix('.sqlite-wal')
        assert marker in reader.execute('SELECT reply FROM task_turns').fetchone()[0]
        assert any(marker.encode() in location.read_bytes() for location in (path, wal))
        reader.rollback()
        retry = store.retention('owner', BEFORE, apply=True)
        assert retry['deleted'] == 0 and retry['storage_cleanup'] == 'wal_truncated'
        assert not wal.read_bytes() and marker.encode() not in path.read_bytes()


def test_retention_protects_active_runs_and_inflight_cancelled_turns(tmp_path):
    store = StepStore(tmp_path / 'checkpoints.sqlite')
    started = run_with_turn(store)
    store.admit_model_attempt(started, 'owner', 'b' * 64)
    store.cancel(started, 'owner')
    incomplete = run_with_turn(store)
    store.cancel(incomplete, 'owner')
    read = store.create_run('owner', artifact='artifact')
    store.prepare(read, 'step', 'owner', artifact='artifact', plan={'declaration': {'effect': 'read'}})
    claim = store.claim(read, 'step', 'owner')['claim']
    store.cancel(read, 'owner')
    active = run_with_turn(store)
    for run in (started, incomplete, read, active):
        date_run(store, run, PAST, PAST)

    result = store.retention('owner', BEFORE, apply=True)
    assert result['deleted'] == 0
    assert result['unsettled_model_attempts'] == result['unfinished_turn'] == result['unsettled_steps'] == result['open'] == 1
    assert store.inspect(started, 'owner')['model_accounting']['unfinished_ordinals'] == [1]
    store.finish(read, 'step', 'owner', claim, {'status': 'ok'})
    assert store.retention('owner', BEFORE, apply=True)['deleted'] == 0  # Late receipt is newer than cutoff.
    with pytest.raises(ValueError, match='timezone'):
        store.retention('owner', '2026-01-02T00:00:00', apply=True)


def test_host_can_cancel_and_clean_up_a_yielded_confirmation_wait(tmp_path):
    path = tmp_path / 'checkpoints.sqlite'
    store = StepStore(path)
    run = store.create_run('owner', artifact='artifact', input_sha256='a' * 64, model_limits=LIMITS,
                           resume_window={'monotonic': monotonic(), 'wall': time(), 'duration': 90, 'binding': {}})
    marker = 'SYNTHETIC_CHECKPOINT_WAIT_CONTEXT'
    assert store.save_continuation(run, 'owner', {'test': marker * 150}, confirmation={'draft_id': 'example'})
    date_run(store, run, PAST, PAST)
    assert marker.encode() in path.read_bytes()
    assert store.retention('owner', BEFORE, apply=True)['open'] == 1
    store.cancel(run, 'owner')
    assert marker.encode() not in path.read_bytes()
    assert store.retention('owner', BEFORE, apply=True)['recent'] == 1
    date_run(store, run, PAST, PAST)
    assert store.retention('owner', BEFORE, apply=True)['deleted'] == 1
