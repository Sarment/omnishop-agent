"""Durable tool checkpoints and owner-bound turn continuation points."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import socket
from time import monotonic, time
from uuid import uuid4

from omnishop.runtime.execution import LimitExceeded, reported_token_components
from omnishop.runtime.recovery import observe_stopped_worker
from omnishop.runtime.sqlite_files import create_private_database, finish_local_delete


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def owner_hash(owner):
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError('A trusted nonempty owner identity is required')
    return sha256(owner.encode()).hexdigest()


class StepConflict(ValueError):
    pass


class RunCancelled(StepConflict):
    """The host cancelled the run before its next admission."""


class StepStore:
    def __init__(self, path):
        self.path = str(path)
        create_private_database(self.path)
        with self._transaction() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS task_runs (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, artifact TEXT NOT NULL,
                state TEXT NOT NULL, created_at TEXT NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS task_steps (
                run_id TEXT NOT NULL, id TEXT NOT NULL, plan TEXT NOT NULL,
                state TEXT NOT NULL, claim TEXT, result TEXT,
                PRIMARY KEY(run_id,id), FOREIGN KEY(run_id) REFERENCES task_runs(id))''')
            db.execute('''CREATE TABLE IF NOT EXISTS task_events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                step_id TEXT, kind TEXT NOT NULL, payload TEXT NOT NULL, recorded_at TEXT NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS task_turns (
                run_id TEXT PRIMARY KEY REFERENCES task_runs(id), input_sha256 TEXT NOT NULL,
                reply TEXT, recorded_at TEXT)''')
            db.execute('''CREATE TABLE IF NOT EXISTS task_continuations (
                run_id TEXT PRIMARY KEY REFERENCES task_turns(run_id), worker_pid INTEGER NOT NULL, worker_host TEXT NOT NULL,
                started_monotonic REAL NOT NULL, started_wall REAL NOT NULL, duration REAL NOT NULL,
                access_binding TEXT NOT NULL, state TEXT, event_sequence INTEGER)''')
            db.execute('''CREATE TABLE IF NOT EXISTS task_confirmation_waits (
                run_id TEXT PRIMARY KEY REFERENCES task_turns(run_id), request TEXT NOT NULL,
                remaining_seconds REAL NOT NULL)''')
            db.execute('CREATE INDEX IF NOT EXISTS task_runs_owner ON task_runs(owner)')
            db.execute('CREATE INDEX IF NOT EXISTS task_events_run ON task_events(run_id, sequence)')

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('PRAGMA secure_delete=ON')
            db.execute('BEGIN IMMEDIATE')
            yield db

    @staticmethod
    def _event(db, run_id, step_id, kind, payload):
        db.execute('INSERT INTO task_events(run_id,step_id,kind,payload,recorded_at) VALUES (?,?,?,?,?)',
                   (run_id, step_id, kind, canonical(payload), datetime.now(timezone.utc).isoformat()))

    @staticmethod
    def _owned(db, run_id, owner):
        row = db.execute('SELECT * FROM task_runs WHERE id=? AND owner=?', (run_id, owner_hash(owner))).fetchone()
        if row is None:
            raise PermissionError('Run unavailable for this owner')
        return row

    def create_run(self, owner, *, artifact, recovery_bindings=None, input_sha256=None, model_limits=None,
                   resume_window=None):
        if not isinstance(artifact, str) or not artifact.strip():
            raise ValueError('An explicit host artifact identity is required')
        if input_sha256 is not None and (not isinstance(input_sha256, str)
                                         or not re.fullmatch(r'[a-f0-9]{64}', input_sha256)):
            raise ValueError('Turn input identity must be a SHA-256 digest')
        if model_limits is not None and (input_sha256 is None
                or not isinstance(model_limits, dict)
                or set(model_limits) != {'max_model_calls', 'max_reported_tokens'}
                or type(model_limits['max_model_calls']) is not int or model_limits['max_model_calls'] < 1
                or (model_limits['max_reported_tokens'] is not None and (
                    type(model_limits['max_reported_tokens']) is not int or model_limits['max_reported_tokens'] < 1))):
            raise ValueError('Model accounting requires a turn, a positive call limit and an optional positive token limit')
        run_id = uuid4().hex
        with self._transaction() as db:
            db.execute('INSERT INTO task_runs VALUES (?,?,?,?,?)',
                       (run_id, owner_hash(owner), artifact, 'active', datetime.now(timezone.utc).isoformat()))
            self._event(db, run_id, None, 'run_created', {'artifact': artifact, 'recovery_bindings': recovery_bindings or {}})
            if input_sha256 is not None:
                db.execute('INSERT INTO task_turns(run_id,input_sha256) VALUES (?,?)', (run_id, input_sha256))
                payload = {'worker_pid': os.getpid(), 'worker_host': socket.gethostname()}
                if model_limits is not None:
                    payload['model_limits'] = model_limits
                self._event(db, run_id, None, 'turn_started', payload)
                if resume_window is not None:
                    db.execute('INSERT INTO task_continuations VALUES (?,?,?,?,?,?,?,NULL,NULL)',
                               (run_id, os.getpid(), socket.gethostname(), resume_window['monotonic'],
                                resume_window['wall'], resume_window['duration'], canonical(resume_window['binding'])))
        return run_id

    @staticmethod
    def _continuation(db, run_id):
        return db.execute('SELECT * FROM task_continuations WHERE run_id=?', (run_id,)).fetchone()

    @staticmethod
    def _last_event(db, run_id):
        return db.execute('SELECT max(sequence) FROM task_events WHERE run_id=?', (run_id,)).fetchone()[0]

    def save_continuation(self, run_id, owner, frame, *, confirmation=None):
        # Keep dict insertion order. The original provider request is serialized
        # from these messages, and its digest includes that JSON representation.
        state = json.dumps(frame, ensure_ascii=False, allow_nan=False)
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            if run['state'] == 'cancelled':
                raise RunCancelled('Run cancelled by host')
            current = self._continuation(db, run_id)
            if (run['state'] != 'active' or current is None or self._turn_has_receipt(db, run_id)
                    or current['worker_pid'] != os.getpid() or current['worker_host'] != socket.gethostname()):
                raise StepConflict('Turn continuation has a different worker or is closed')
            accounting = self._stored_model_accounting(db, run_id)
            if accounting is None or accounting['unfinished_ordinals'] or db.execute(
                    "SELECT 1 FROM task_steps WHERE run_id=? AND state!='finished'", (run_id,)).fetchone():
                return False
            if confirmation is not None:
                remaining = self._continuation_remaining(current)
                db.execute('INSERT INTO task_confirmation_waits VALUES (?,?,?)',
                           (run_id, canonical(confirmation), remaining))
                db.execute("UPDATE task_runs SET state='waiting_confirmation' WHERE id=?", (run_id,))
                self._event(db, run_id, None, 'turn_waiting_confirmation', confirmation)
            db.execute('UPDATE task_continuations SET state=?,event_sequence=? WHERE run_id=?',
                       (state, self._last_event(db, run_id), run_id))
        return True

    @staticmethod
    def _continuation_remaining(current):
        elapsed = (monotonic() - current['started_monotonic'], time() - current['started_wall'])
        remaining = current['duration'] - max(elapsed)
        if min(elapsed) < 0 or remaining <= 0:
            raise LimitExceeded('turn_deadline')
        return remaining

    def claim_continuation(self, run_id, owner, *, artifact, binding, observe_confirmation=None):
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            current = self._continuation(db, run_id)
            if (run['artifact'] != artifact or run['state'] not in {'active', 'waiting_confirmation'} or current is None
                    or current['state'] is None or self._turn_has_receipt(db, run_id)
                    or current['access_binding'] != canonical(binding)):
                raise StepConflict('Run has no continuation for this artifact and access')
            if current['event_sequence'] != self._last_event(db, run_id):
                raise StepConflict('Run advanced beyond its saved continuation point')
            if binding['order_reads'] and self._unresolved_writes(db, owner):
                raise StepConflict('An unresolved write must be checked before continuing')
            waiting = db.execute('SELECT request,remaining_seconds FROM task_confirmation_waits WHERE run_id=?',
                                 (run_id,)).fetchone()
            paused = run['state'] == 'waiting_confirmation'
            worker = None if paused else observe_stopped_worker(dict(current))
            confirmed = None
            if waiting is not None:
                if observe_confirmation is None:
                    raise StepConflict('Trusted confirmation observation is required')
                confirmed = observe_confirmation(json.loads(waiting['request']), allow_submitted=not paused)
                if confirmed is None:
                    raise StepConflict('The exact draft needs valid trusted confirmation')
            if paused:
                if waiting is None:
                    raise StepConflict('Missing confirmation wait record')
                remaining = waiting['remaining_seconds']
                db.execute("UPDATE task_runs SET state='active' WHERE id=?", (run_id,))
                db.execute('UPDATE task_continuations SET started_monotonic=?,started_wall=?,duration=? WHERE run_id=?',
                           (monotonic(), time(), remaining, run_id))
                self._event(db, run_id, None, 'turn_confirmation_observed',
                            {'request': json.loads(waiting['request']), 'confirmed_at': confirmed['confirmed_at']})
            else:
                remaining = self._continuation_remaining(current)
            accounting = self._stored_model_accounting(db, run_id)
            step_count = db.execute('SELECT count(*) FROM task_steps WHERE run_id=?', (run_id,)).fetchone()[0]
            frame = json.loads(current['state'])
            self._event(db, run_id, None, 'turn_continuation_claimed', {'previous_worker': worker,
                        'worker_pid': os.getpid(), 'worker_host': socket.gethostname()})
            db.execute('UPDATE task_continuations SET worker_pid=?,worker_host=?,event_sequence=? WHERE run_id=?',
                       (os.getpid(), socket.gethostname(), self._last_event(db, run_id), run_id))
        return {'frame': frame, 'accounting': accounting, 'step_count': step_count, 'remaining_seconds': remaining,
                'confirmation': confirmed}

    @staticmethod
    def _model_accounting(events):
        limits, pending, completed = None, set(), []
        for event in events:
            kind, payload = event['kind'], event['payload']
            if kind == 'turn_started':
                limits = payload.get('model_limits')
            elif kind == 'model_attempt_admitted':
                pending.add(payload['ordinal'])
            elif kind == 'model_attempt_finished':
                pending.remove(payload['ordinal'])
                completed.append(payload['reported_usage'])
        if limits is None:
            return None
        admitted = len(pending) + len(completed)
        reported = sum(sum(usage.values()) for usage in completed)
        return {'limits': limits, 'admitted_attempts': admitted,
                'remaining_model_attempts': max(0, limits['max_model_calls'] - admitted),
                'unfinished_ordinals': sorted(pending),
                'completed_attempts_with_missing_usage': sum(len(usage) < 2 for usage in completed),
                'reported_tokens_lower_bound': reported}

    def _stored_model_accounting(self, db, run_id):
        rows = db.execute("""SELECT kind,payload FROM task_events WHERE run_id=?
            AND kind IN ('turn_started','model_attempt_admitted','model_attempt_finished') ORDER BY sequence""", (run_id,))
        return self._model_accounting({'kind': row['kind'], 'payload': json.loads(row['payload'])} for row in rows)

    def admit_model_attempt(self, run_id, owner, request_sha256):
        if not isinstance(request_sha256, str) or not re.fullmatch(r'[a-f0-9]{64}', request_sha256):
            raise ValueError('Model request identity must be a SHA-256 digest')
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            if run['state'] == 'cancelled':
                raise RunCancelled('Run cancelled by host')
            if run['state'] != 'active' or self._turn_has_receipt(db, run_id):
                raise StepConflict('Run does not admit new model attempts')
            accounting = self._stored_model_accounting(db, run_id)
            if accounting is None or accounting['unfinished_ordinals']:
                raise StepConflict('Model accounting is unavailable or the previous attempt is unresolved')
            if not accounting['remaining_model_attempts']:
                raise LimitExceeded('model_call_limit')
            token_cap = accounting['limits']['max_reported_tokens']
            if token_cap is not None and accounting['reported_tokens_lower_bound'] >= token_cap:
                raise LimitExceeded('reported_token_limit')
            ordinal = accounting['admitted_attempts'] + 1
            self._event(db, run_id, None, 'model_attempt_admitted', {'ordinal': ordinal, 'request_sha256': request_sha256})
        return ordinal

    def finish_model_attempt(self, run_id, owner, ordinal, *, status, metadata):
        if type(ordinal) is not int or status not in {'ok', 'error'}:
            raise ValueError('Invalid model attempt receipt')
        with self._transaction() as db:
            self._owned(db, run_id, owner)
            accounting = self._stored_model_accounting(db, run_id)
            if accounting is None or accounting['unfinished_ordinals'] != [ordinal]:
                raise StepConflict('Model attempt is missing or already finished')
            self._event(db, run_id, None, 'model_attempt_finished', {
                'ordinal': ordinal, 'status': status, 'reported_usage': reported_token_components(metadata)})

    @staticmethod
    def _turn_has_receipt(db, run_id):
        return db.execute('SELECT 1 FROM task_turns WHERE run_id=? AND reply IS NOT NULL', (run_id,)).fetchone() is not None

    def finish_turn(self, run_id, owner, reply):
        """Persist the accepted reply independently of any unresolved tool outcome."""
        if not isinstance(reply, dict) or not isinstance(reply.get('status'), str) or not reply['status']:
            raise ValueError('Turn receipt requires a structured reply with a status')
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            if run['state'] == 'waiting_confirmation':
                raise StepConflict('A waiting turn does not yet have a final receipt')
            if run['state'] == 'cancelled':
                diagnostics = reply.get('diagnostics', {}) | {'reason': 'host_cancelled_tool_run'}
                reply = reply | {'status': 'cancelled', 'text': None, 'citations': [], 'diagnostics': diagnostics}
            encoded = canonical(reply)
            changed = db.execute('''UPDATE task_turns SET reply=?, recorded_at=?
                WHERE run_id=? AND reply IS NULL''',
                (encoded, datetime.now(timezone.utc).isoformat(), run_id)).rowcount
            if changed != 1:
                raise StepConflict('Turn is missing or already has a receipt')
            db.execute('DELETE FROM task_continuations WHERE run_id=?', (run_id,))
            db.execute('DELETE FROM task_confirmation_waits WHERE run_id=?', (run_id,))
            self._event(db, run_id, None, 'turn_reply_recorded', {'reply_sha256': sha256(encoded.encode()).hexdigest()})
            pending = db.execute("SELECT 1 FROM task_steps WHERE run_id=? AND state!='finished' LIMIT 1", (run_id,)).fetchone()
            accounting = self._stored_model_accounting(db, run_id)
            model_pending = accounting is not None and bool(accounting['unfinished_ordinals'])
            if run['state'] == 'active' and pending is None and not model_pending:
                db.execute("UPDATE task_runs SET state='completed' WHERE id=?", (run_id,))
                self._event(db, run_id, None, 'run_completed', {})
        return reply

    def run_state(self, run_id, owner):
        """Check the owner-bound admission state without loading private payloads."""
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            return self._owned(db, run_id, owner)['state']

    def recent_runs(self, owner, *, limit=20):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('Limit must be between 1 and 100')
        with self._transaction() as db:
            rows = db.execute('''SELECT r.id AS run_id,r.artifact,r.state,r.created_at,
                CASE WHEN t.run_id IS NULL THEN 'legacy_tool_run'
                     WHEN t.reply IS NOT NULL THEN 'reply_recorded'
                     ELSE 'no_reply_recorded' END AS turn_state
                FROM task_runs r LEFT JOIN task_turns t ON t.run_id=r.id
                WHERE r.owner=? ORDER BY r.rowid DESC LIMIT ?''', (owner_hash(owner), limit))
            return [dict(row) for row in rows]

    def trace(self, run_id, owner):
        """Owner-bound recovery timeline without tool, conversation or receipt payloads."""
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            events = db.execute('''SELECT kind,recorded_at,step_id FROM task_events
                WHERE run_id=? ORDER BY sequence''', (run_id,)).fetchall()
            steps = db.execute('SELECT state,count(*) AS count FROM task_steps WHERE run_id=? GROUP BY state',
                               (run_id,)).fetchall()
            return {'run_id_sha256': sha256(canonical(run_id).encode()).hexdigest(), 'artifact_id': run['artifact'],
                    'state': run['state'], 'reply_recorded': self._turn_has_receipt(db, run_id),
                    'model_accounting': self._stored_model_accounting(db, run_id),
                    'step_counts': {row['state']: row['count'] for row in steps},
                    'events': [{'kind': row['kind'], 'recorded_at': row['recorded_at'],
                                **({'step_id_sha256': sha256(canonical(row['step_id']).encode()).hexdigest()}
                                   if row['step_id'] is not None else {})} for row in events]}

    def retention(self, owner, before, *, apply=False):
        """Preview or remove old, closed checkpoints with settled steps and model attempts."""
        if not isinstance(before, str) or type(apply) is not bool:
            raise ValueError('Retention requires an ISO timestamp and an explicit apply flag')
        cutoff = datetime.fromisoformat(before)
        if cutoff.utcoffset() is None:
            raise ValueError('Retention timestamp must be timezone aware')
        counts = {'eligible': 0, 'deleted': 0, 'recent': 0, 'open': 0, 'unsettled_steps': 0,
                  'unsettled_model_attempts': 0, 'unfinished_turn': 0, 'unknown_time': 0}
        with self._transaction() as db:
            runs = db.execute('''SELECT r.id,r.state,r.created_at,
                (SELECT max(recorded_at) FROM task_events WHERE run_id=r.id) AS last_activity,
                EXISTS(SELECT 1 FROM task_steps WHERE run_id=r.id AND state IN ('running','uncertain')) AS pending_step,
                EXISTS(SELECT 1 FROM task_turns WHERE run_id=r.id AND reply IS NULL) AS unfinished_turn,
                EXISTS(SELECT 1 FROM task_continuations WHERE run_id=r.id) AS continuation,
                EXISTS(SELECT 1 FROM task_confirmation_waits WHERE run_id=r.id) AS confirmation_wait
                FROM task_runs r WHERE r.owner=?''', (owner_hash(owner),)).fetchall()
            for run in runs:
                try:
                    times = [datetime.fromisoformat(run[key]) for key in ('created_at', 'last_activity')]
                    if any(value.utcoffset() is None for value in times):
                        raise ValueError('Missing timezone')
                except (TypeError, ValueError):
                    counts['unknown_time'] += 1
                    continue
                if max(times) >= cutoff:
                    counts['recent'] += 1
                elif run['pending_step']:
                    counts['unsettled_steps'] += 1
                elif run['state'] not in ('completed', 'cancelled') or run['continuation'] or run['confirmation_wait']:
                    counts['open'] += 1
                elif (accounting := self._stored_model_accounting(db, run['id'])) and accounting['unfinished_ordinals']:
                    counts['unsettled_model_attempts'] += 1
                elif run['unfinished_turn'] and not self._cancelled_while_waiting(db, run['id']):
                    counts['unfinished_turn'] += 1
                else:
                    counts['eligible'] += 1
                    if apply:
                        self._delete_run(db, run['id'])
                        counts['deleted'] += 1
        result = {'before': cutoff.astimezone(timezone.utc).isoformat(), 'applied': apply, **counts}
        if apply:
            result['storage_cleanup'] = finish_local_delete(self.path)
        return result

    @staticmethod
    def _cancelled_while_waiting(db, run_id):
        row = db.execute("SELECT payload FROM task_events WHERE run_id=? AND kind='run_cancelled'",
                         (run_id,)).fetchone()
        # The wait transaction had already yielded ownership before the cancel transaction.
        return row is not None and json.loads(row['payload']).get('previous_state') == 'waiting_confirmation'

    @staticmethod
    def _delete_run(db, run_id):
        for table in ('task_confirmation_waits', 'task_continuations', 'task_turns', 'task_steps', 'task_events'):
            db.execute(f'DELETE FROM {table} WHERE run_id=?', (run_id,))
        db.execute('DELETE FROM task_runs WHERE id=?', (run_id,))

    def prepare(self, run_id, step_id, owner, *, artifact, plan):
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError('Step identity is required')
        encoded = canonical(plan)
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            if run['artifact'] != artifact:
                raise StepConflict('Run artifact differs from the host runtime')
            row = db.execute('SELECT plan FROM task_steps WHERE run_id=? AND id=?', (run_id, step_id)).fetchone()
            if row:
                if row['plan'] != encoded:
                    raise StepConflict('Step tool, version, policy or arguments changed')
                return
            if run['state'] != 'active' or self._turn_has_receipt(db, run_id):
                raise StepConflict('Run does not admit new steps')
            db.execute('INSERT INTO task_steps VALUES (?,?,?,?,NULL,NULL)', (run_id, step_id, encoded, 'prepared'))
            self._event(db, run_id, step_id, 'step_prepared', {'plan_sha256': sha256(encoded.encode()).hexdigest()})

    def claim(self, run_id, step_id, owner):
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            row = db.execute('SELECT * FROM task_steps WHERE run_id=? AND id=?', (run_id, step_id)).fetchone()
            if row is None:
                raise StepConflict('Step not prepared')
            if row['state'] != 'prepared':
                return {'state': row['state'], 'result': json.loads(row['result']) if row['result'] else None}
            if run['state'] != 'active':
                return {'state': 'cancelled' if run['state'] == 'cancelled' else 'run_closed'}
            if self._turn_has_receipt(db, run_id):
                return {'state': 'run_closed'}
            # A new run or artifact must not hide an unresolved side effect.
            if json.loads(row['plan']).get('declaration', {}).get('effect') == 'write':
                if self._unresolved_writes(db, owner):
                    return {'state': 'blocked_by_unresolved_write'}
            claim = uuid4().hex
            db.execute("UPDATE task_steps SET state='running',claim=? WHERE run_id=? AND id=?", (claim, run_id, step_id))
            self._event(db, run_id, step_id, 'step_started', {'worker_pid': os.getpid(), 'worker_host': socket.gethostname()})
            return {'state': 'claimed', 'claim': claim}

    @staticmethod
    def _unresolved_writes(db, owner):
        rows = db.execute('''SELECT s.run_id,s.id,s.state,s.plan,r.artifact
            FROM task_steps s JOIN task_runs r ON r.id=s.run_id
            WHERE r.owner=? AND s.state IN ('running','uncertain')
            ORDER BY r.rowid,s.rowid''', (owner_hash(owner),))
        pending = []
        for row in rows:
            plan = json.loads(row['plan'])
            if plan.get('declaration', {}).get('effect') == 'write':
                pending.append({'run_id': row['run_id'], 'step_id': row['id'], 'state': row['state'],
                                'artifact_id': row['artifact'], 'tool': plan['tool'], 'arguments': plan['arguments']})
        return pending

    def unresolved_writes(self, owner):
        """Trusted host read: enforce consent before disclosing private plans.

        Includes cancelled runs and older artifacts; never guesses backend state.
        """
        with self._transaction() as db:
            return self._unresolved_writes(db, owner)

    def finish(self, run_id, step_id, owner, claim, result):
        encoded = canonical(result)
        state = 'uncertain' if result.get('status') == 'write_outcome_unknown' else 'finished'
        with self._transaction() as db:
            self._owned(db, run_id, owner)
            changed = db.execute("UPDATE task_steps SET state=?, result=? WHERE run_id=? AND id=? AND state='running' AND claim=?",
                                 (state, encoded, run_id, step_id, claim)).rowcount
            if changed != 1:
                raise StepConflict('Stale or invalid step claim')
            # Cancellation prevents new work; it must not erase a late write receipt.
            self._event(db, run_id, step_id, 'step_' + state, {'result': result})

    def cancel(self, run_id, owner):
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            if run['state'] == 'completed':
                raise StepConflict('Completed run cannot be cancelled')
            if run['state'] != 'cancelled':
                db.execute("UPDATE task_runs SET state='cancelled' WHERE id=?", (run_id,))
                db.execute('DELETE FROM task_continuations WHERE run_id=?', (run_id,))
                db.execute('DELETE FROM task_confirmation_waits WHERE run_id=?', (run_id,))
                self._event(db, run_id, None, 'run_cancelled', {'semantics': 'stop_new_model_and_tool_work_at_boundaries',
                                                               'previous_state': run['state']})

    def reconcile(self, run_id, step_id, owner, *, expected_plan_sha256, result, observation):
        """Trusted host only, after stopping the old worker and checking backend.

        An observation is audit evidence, not an automatically verified oracle.
        This API never re-executes a tool or grants user confirmation.
        """
        if (not isinstance(result, dict) or not isinstance(result.get('status'), str)
                or not result['status'] or result['status'] in {'write_outcome_unknown', 'reconciliation_required'}
                or not isinstance(observation, str) or not observation.strip()):
            raise ValueError('A resolved backend observation and result are required')
        encoded = canonical(result)
        with self._transaction() as db:
            self._owned(db, run_id, owner)
            row = db.execute('SELECT * FROM task_steps WHERE run_id=? AND id=?', (run_id, step_id)).fetchone()
            if (row is None or row['state'] not in {'running', 'uncertain'}
                    or sha256(row['plan'].encode()).hexdigest() != expected_plan_sha256):
                raise StepConflict('Reconciliation requires the exact unresolved step plan')
            db.execute("UPDATE task_steps SET state='finished',result=?,claim=NULL WHERE run_id=? AND id=?",
                       (encoded, run_id, step_id))
            self._event(db, run_id, step_id, 'step_reconciled', {'result': result, 'observation': observation,
                                                             'method': 'trusted_host_backend_lookup'})

    def complete(self, run_id, owner):
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            pending = db.execute("SELECT count(*) FROM task_steps WHERE run_id=? AND state!='finished'", (run_id,)).fetchone()[0]
            turn = db.execute('SELECT reply FROM task_turns WHERE run_id=?', (run_id,)).fetchone()
            accounting = self._stored_model_accounting(db, run_id)
            if (run['state'] != 'active' or pending or (turn is not None and turn['reply'] is None)
                    or (accounting is not None and accounting['unfinished_ordinals'])):
                raise StepConflict('Only active runs with all steps finished can complete')
            db.execute("UPDATE task_runs SET state='completed' WHERE id=?", (run_id,))
            self._event(db, run_id, None, 'run_completed', {})

    def inspect(self, run_id, owner):
        with self._transaction() as db:
            run = self._owned(db, run_id, owner)
            steps = [dict(row) for row in db.execute('SELECT id,plan,state,result FROM task_steps WHERE run_id=? ORDER BY rowid', (run_id,))]
            events = [dict(row) for row in db.execute('SELECT sequence,step_id,kind,payload FROM task_events WHERE run_id=? ORDER BY sequence', (run_id,))]
            turn = db.execute('SELECT input_sha256, reply, recorded_at FROM task_turns WHERE run_id=?', (run_id,)).fetchone()
            continuation = db.execute('SELECT event_sequence FROM task_continuations WHERE run_id=?', (run_id,)).fetchone()
            waiting = db.execute('SELECT request FROM task_confirmation_waits WHERE run_id=?', (run_id,)).fetchone()
        continuation_state = 'unavailable'
        if continuation is not None and continuation['event_sequence'] is not None:
            continuation_state = ('boundary_saved' if continuation['event_sequence'] == events[-1]['sequence']
                                  else 'advanced_past_boundary')
        events = [{**event, 'payload': json.loads(event['payload'])} for event in events]
        return {'run_id': run_id, 'artifact': run['artifact'], 'state': run['state'],
                'model_accounting': self._model_accounting(events),
                'confirmation_wait': json.loads(waiting['request']) if waiting is not None else None,
                'turn': None if turn is None else {
                    'state': 'reply_recorded' if turn['reply'] is not None else 'no_reply_recorded',
                    'continuation_state': continuation_state,
                    'input_sha256': turn['input_sha256'], 'recorded_at': turn['recorded_at'],
                    'reply': json.loads(turn['reply']) if turn['reply'] is not None else None},
                'steps': [{**step, 'plan': json.loads(step['plan']), 'result': json.loads(step['result']) if step['result'] else None} for step in steps],
                'events': events}
