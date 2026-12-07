"""Atomic local version selection. Does not deploy services or certify answers."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3

from omnishop.runtime.artifacts import VerifiedArtifact, digest
from omnishop.runtime.step_store import canonical


GATE_CHECKS = frozenset({'offline_regression', 'security_boundaries', 'knowledge_review',
                         'acceptance_input_review', 'acceptance_answers', 'performance', 'cost_accounting'})


class ReleaseBlocked(ValueError):
    pass


def read_selection(path, channel):
    """Read one committed selection and its authorizing event without creating a database."""
    if not isinstance(channel, str) or not re.fullmatch('[a-z][a-z0-9_-]{0,39}', channel):
        raise ValueError('Invalid release channel')
    path = Path(path).resolve()
    if not path.is_file():
        raise ReleaseBlocked('Release database does not exist')
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute('''SELECT c.name AS channel, c.artifact AS artifact_id, c.revision,
                a.manifest_path, a.root, e.operation, e.gate
            FROM release_channels c JOIN release_artifacts a ON a.id=c.artifact
            JOIN release_events e ON e.channel=c.name AND e.artifact=c.artifact AND e.revision=c.revision
            WHERE c.name=?''', (channel,)).fetchmany(2)
    if len(rows) != 1:
        raise ReleaseBlocked('Channel has no uniquely recorded release selection')
    result = dict(rows[0])
    result['gate'] = json.loads(result['gate'])
    return result


def evidence_path(directory, reference):
    if not isinstance(reference, dict) or not isinstance(reference.get('path'), str):
        raise ReleaseBlocked('Malformed gate evidence')
    relative = Path(reference['path'])
    target = (directory / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not target.is_relative_to(directory):
        raise ReleaseBlocked('Gate evidence must stay within its evidence directory')
    return target


def check_gate(path, artifact_id):
    path = Path(path).resolve()
    raw = path.read_bytes()
    gate = json.loads(raw)
    if (not isinstance(gate, dict) or gate.get('schema') != 'omnishop-release-gate-v1' or gate.get('artifact_id') != artifact_id
            or not isinstance(gate.get('checks'), dict) or set(gate['checks']) != GATE_CHECKS):
        raise ReleaseBlocked('Gate must cover every release check for this exact artifact')
    blocked = []
    for name, check in gate['checks'].items():
        if not isinstance(check, dict) or check.get('verdict') != 'pass':
            blocked.append(name)
            continue
        if (not isinstance(check.get('reviewer_id'), str) or not check['reviewer_id'].strip()
                or not isinstance(check.get('method'), str) or check['method'] not in {'human', 'external_model', 'offline_check'}
                or not isinstance(check.get('explanation'), str) or not check['explanation'].strip()
                or not isinstance(check.get('evidence'), list) or not check['evidence']):
            raise ReleaseBlocked('Passing checks need reviewer, method, explanation and evidence')
        if name in {'knowledge_review', 'acceptance_input_review', 'acceptance_answers'} and check['method'] == 'offline_check':
            raise ReleaseBlocked('Offline tests cannot substitute for semantic review')
        for reference in check['evidence']:
            target = evidence_path(path.parent, reference)
            if not target.is_file() or digest(target) != reference.get('sha256'):
                raise ReleaseBlocked('Gate evidence missing or changed')
    if blocked:
        raise ReleaseBlocked('Unpassed release checks: ' + ', '.join(sorted(blocked)))
    return {'sha256': sha256(raw).hexdigest(), 'report': gate,
            'scope': 'Host review records and evidence integrity, not machine-verified semantic truth or reviewer identity'}


class ReleaseStore:
    def __init__(self, path, *, review_validator=None):
        self.path = str(path)
        self.review_validator = review_validator
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            descriptor = None
        if descriptor is not None:
            os.close(descriptor)
        with self._transaction() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS release_artifacts (
                id TEXT PRIMARY KEY, manifest_path TEXT NOT NULL, root TEXT NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS release_channels (
                name TEXT PRIMARY KEY, artifact TEXT NOT NULL, revision INTEGER NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS release_events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, channel TEXT NOT NULL,
                previous_artifact TEXT, artifact TEXT NOT NULL, revision INTEGER NOT NULL,
                operation TEXT NOT NULL, gate TEXT NOT NULL, recorded_at TEXT NOT NULL)''')

    @contextmanager
    def _transaction(self):
        with sqlite3.connect(self.path, timeout=10) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE')
            yield db

    def register(self, artifact, registry):
        if not isinstance(artifact, VerifiedArtifact):
            raise ValueError('Register a VerifiedArtifact, not a label')
        identity = artifact.check(registry)
        with self._transaction() as db:
            old = db.execute('SELECT * FROM release_artifacts WHERE id=?', (identity,)).fetchone()
            if old and (old['manifest_path'] != str(artifact.path) or old['root'] != str(artifact.root)):
                raise ReleaseBlocked('Registered artifact location is immutable')
            db.execute('INSERT OR IGNORE INTO release_artifacts VALUES (?,?,?)',
                       (identity, str(artifact.path), str(artifact.root)))
        return identity

    def switch(self, channel, artifact_id, *, expected_revision, gate_path, registry, rollback=False):
        if (not isinstance(channel, str) or not re.fullmatch('[a-z][a-z0-9_-]{0,39}', channel)
                or type(expected_revision) is not int or expected_revision < 0):
            raise ValueError('Channel and expected revision are required')
        gate = check_gate(gate_path, artifact_id)
        with self._transaction() as db:
            current = db.execute('SELECT * FROM release_channels WHERE name=?', (channel,)).fetchone()
            revision = current['revision'] if current else 0
            if revision != expected_revision:
                raise ReleaseBlocked('Channel changed; reread its revision before switching')
            if current and current['artifact'] == artifact_id:
                raise ReleaseBlocked('Channel already selects this artifact')
            row = db.execute('SELECT * FROM release_artifacts WHERE id=?', (artifact_id,)).fetchone()
            if row is None:
                raise ReleaseBlocked('Target artifact is not registered')
            if rollback:
                prior = db.execute('SELECT previous_artifact FROM release_events WHERE channel=? ORDER BY sequence DESC LIMIT 1', (channel,)).fetchone()
                if not prior or prior['previous_artifact'] != artifact_id:
                    raise ReleaseBlocked('Rollback must select the immediately previous artifact')
            artifact = VerifiedArtifact(row['manifest_path'], root=row['root'])
            if artifact.artifact_id != artifact_id:
                raise ReleaseBlocked('Registered manifest changed identity')
            artifact.check(registry)
            if self.review_validator is not None:
                gate['validated_reviews'] = self.review_validator(artifact, gate_path, gate['report'])
            previous = current['artifact'] if current else None
            db.execute('INSERT INTO release_channels VALUES (?,?,?) ON CONFLICT(name) DO UPDATE SET artifact=excluded.artifact,revision=excluded.revision',
                       (channel, artifact_id, revision + 1))
            db.execute('INSERT INTO release_events(channel,previous_artifact,artifact,revision,operation,gate,recorded_at) VALUES (?,?,?,?,?,?,?)',
                       (channel, previous, artifact_id, revision + 1, 'rollback' if rollback else 'select',
                        canonical(gate), datetime.now(timezone.utc).isoformat()))
        return {'channel': channel, 'artifact_id': artifact_id, 'revision': revision + 1,
                'operation': 'rollback' if rollback else 'select', 'deployment_performed': False}

    def inspect(self, channel):
        with self._transaction() as db:
            row = db.execute('SELECT * FROM release_channels WHERE name=?', (channel,)).fetchone()
            events = [dict(event) for event in db.execute('SELECT * FROM release_events WHERE channel=? ORDER BY sequence', (channel,))]
        return {'selection': dict(row) if row else None,
                'events': [{**event, 'gate': json.loads(event['gate'])} for event in events],
                'deployment_performed': False}
