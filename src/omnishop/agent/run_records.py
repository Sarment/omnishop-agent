"""Optional local run records, with an allowlist for operational telemetry."""

from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
import sqlite3
from uuid import uuid4

from omnishop.agent.catalog_tasks import valid_catalog_tasks
from omnishop.runtime.sqlite_files import create_private_database


class RunRecords:
    def __init__(self, path, *, include_content=False, owner_id=None):
        self.path = str(path)
        self.include_content = include_content
        if owner_id is not None and (not isinstance(owner_id, str) or not owner_id.strip()):
            raise ValueError('owner_id must be a nonempty trusted host identity')
        self.owner_hash = value_hash(owner_id) if owner_id is not None else None
        create_private_database(self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, session TEXT NOT NULL, record TEXT NOT NULL)")
            if 'owner_hash' not in {row[1] for row in db.execute('PRAGMA table_info(runs)')}:
                db.execute('ALTER TABLE runs ADD COLUMN owner_hash TEXT')

    def append(self, session, record, *, secrets=()):
        run_id = uuid4().hex
        if self.include_content:
            saved = redact(record, secrets)
            saved['content_redacted'] = saved != record
            saved['recording_mode'] = 'content_with_secret_redaction'
            saved['privacy_notice'] = 'Opt-in plaintext transcripts may contain personal information; not encrypted.'
        else:
            saved = redact(metadata_record(record), secrets)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            owners = {row[0] for row in db.execute('SELECT owner_hash FROM runs WHERE session=?', (session,))}
            if owners and owners != {self.owner_hash}:
                raise ValueError('Session belongs to a different or unbound owner')
            db.execute("INSERT INTO runs (id, session, record, owner_hash) VALUES (?, ?, ?, ?)",
                       (run_id, session, json.dumps(saved, ensure_ascii=False), self.owner_hash))
        return run_id

    def restore_session(self, session):
        """Restore accepted turns only from opt-in content records.

        Permissions, order ownership, drafts and confirmation state are never
        restored from a transcript; a new host must inject those afresh.
        """
        with closing(sqlite3.connect(self.path)) as db:
            stored = db.execute('SELECT record, owner_hash FROM runs WHERE session=? ORDER BY rowid', (session,)).fetchall()
        if any(owner != self.owner_hash for _, owner in stored):
            raise ValueError('Session owner mismatch or legacy session has no verified owner')
        rows = [json.loads(raw) for raw, _ in stored]
        if not rows:
            raise ValueError('Session not found')
        if any(row.get('recording_mode') != 'content_with_secret_redaction' for row in rows):
            raise ValueError('Session content was not recorded; metadata-only logs cannot restore history')
        if any(row.get('content_redacted') for row in rows):
            raise ValueError('Session content was redacted and cannot be restored safely')
        history = []
        private_seen = False
        follow_seen = False
        for row in rows:
            turn = row.get('accepted_turn')
            if 'accepted_turn_recorded' in row and type(row['accepted_turn_recorded']) is not bool:
                raise ValueError('Invalid accepted turn marker')
            if row.get('accepted_turn_recorded') is False:
                if turn is not None:
                    raise ValueError('Session history marker contradicts accepted turn')
                continue
            if not isinstance(turn, dict) or not isinstance(turn.get('messages'), list) or not isinstance(turn.get('refs'), list):
                raise ValueError('Session record lacks an accepted turn')
            if not turn['messages'] or not all(isinstance(ref, str) and ref for ref in turn['refs']):
                raise ValueError('Invalid accepted turn history')
            for message in turn['messages']:
                if (not isinstance(message, dict) or message.get('role') not in {'user', 'assistant', 'tool'}
                        or not isinstance(message.get('content'), str)):
                    raise ValueError('Invalid accepted turn message role or content')
                if message['role'] == 'tool':
                    if not isinstance(message.get('name'), str) or not message['name']:
                        raise ValueError('Invalid accepted turn tool name')
                    try:
                        result = json.loads(message['content'])
                    except (TypeError, ValueError) as error:
                        raise ValueError('Invalid accepted turn tool result') from error
                    if not isinstance(result, dict) or not isinstance(result.get('status'), str) or 'data' not in result:
                        raise ValueError('Invalid accepted turn tool result')
            restored = {'messages': turn['messages'], 'refs': turn['refs']}
            private_seen = private_seen or any(ref.startswith(('order:', 'orders:', 'after_sales:')) for ref in turn['refs']) or any(
                message.get('role') == 'tool' and message.get('name') in {
                    'search_orders', 'get_order_details', 'analyze_orders', 'check_after_sales',
                    'draft_after_sales', 'submit_after_sales', 'get_after_sales_request'}
                for message in turn['messages'])
            if 'contains_private_context' in turn:
                if type(turn['contains_private_context']) is not bool:
                    raise ValueError('Invalid private context marker')
                private_seen = private_seen or turn['contains_private_context']
            restored['contains_private_context'] = private_seen
            if 'contains_follow_context' in turn and type(turn['contains_follow_context']) is not bool:
                raise ValueError('Invalid followed-store context marker')
            follow_seen = (follow_seen or turn.get('contains_follow_context', False)
                           or any(ref.startswith('follows:') for ref in turn['refs'])
                           or any(message.get('name') == 'list_followed_store_arrivals' for message in turn['messages']))
            if follow_seen:
                restored['contains_follow_context'] = True
            if 'preference_revision' in turn:
                revision = turn['preference_revision']
                if not isinstance(revision, str) or not re.fullmatch('[a-f0-9]{32}', revision):
                    raise ValueError('Invalid preference revision marker')
                restored['preference_revision'] = revision
            if 'catalog_tasks' in turn:
                if not valid_catalog_tasks(turn['catalog_tasks']):
                    raise ValueError('Invalid accepted catalog search state')
                restored['catalog_tasks'] = turn['catalog_tasks']
            if 'asked_clarification' in turn:
                if turn['asked_clarification'] is not True or [m['role'] for m in turn['messages']] != ['user', 'assistant']:
                    raise ValueError('Invalid clarification marker')
                restored['asked_clarification'] = True
            # The database owner binding takes precedence over transcript fields.
            owner = self.owner_hash or turn.get('history_owner_hash')
            if owner is not None:
                if not isinstance(owner, str) or not re.fullmatch('[0-9a-f]{64}', owner):
                    raise ValueError('Invalid history owner binding')
                if turn.get('history_owner_hash', owner) != owner:
                    raise ValueError('History owner conflicts with record owner')
                restored['history_owner_hash'] = owner
            history.append(restored)
        if not history:
            raise ValueError('Session has no accepted turns to restore')
        return history[-6:]

    def delete_session(self, session):
        """Delete every local record for a session and return the row count."""
        if not isinstance(session, str) or not session.strip():
            raise ValueError('session is required')
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('PRAGMA secure_delete = ON')
            if self.owner_hash is None:
                cursor = db.execute('DELETE FROM runs WHERE session=?', (session,))
            else:
                cursor = db.execute('DELETE FROM runs WHERE session=? AND owner_hash=?', (session, self.owner_hash))
            return cursor.rowcount

    def purge_before(self, before):
        """Delete records strictly older than an aware ISO timestamp."""
        if not isinstance(before, str):
            raise ValueError('before must be an ISO timestamp')
        cutoff = datetime.fromisoformat(before)
        if cutoff.utcoffset() is None:
            raise ValueError('before must be timezone aware')
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('PRAGMA secure_delete = ON')
            rows = db.execute('SELECT id, record FROM runs' + (' WHERE owner_hash=?' if self.owner_hash else ''),
                              (self.owner_hash,) if self.owner_hash else ()).fetchall()
            ids = []
            for run_id, raw in rows:
                try:
                    recorded = datetime.fromisoformat(json.loads(raw)['recorded_at'])
                    if recorded.utcoffset() is None:
                        continue
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    continue  # Do not delete malformed records implicitly.
                if recorded < cutoff:
                    ids.append(run_id)
            if ids:
                db.executemany('DELETE FROM runs WHERE id=?', ((run_id,) for run_id in ids))
            return len(ids)


def value_hash(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def metadata_diagnostics(diagnostics):
    saved = {key: diagnostics[key] for key in ('reason', 'history_reset_reason', 'preference_context')
             if key in diagnostics}
    fields = {
        'budget': ('model_call_attempts', 'tool_execution_attempts', 'reported_tokens', 'calls_missing_usage',
                   'elapsed_seconds', 'deadline_semantics', 'token_limit_semantics'),
        'context': ('omitted_accepted_turns', 'retained_accepted_turns', 'initial_request_bytes', 'scope'),
        'after_sales_waits': ('total_pending_drafts', 'scope'),
        'checkpoint': ('artifact_id', 'tool_attempts', 'storage_error', 'scope', 'pending_write_context_count',
                       'resumed', 'turn_receipt'),
    }
    for group, keys in fields.items():
        selected = diagnostics.get(group)
        if isinstance(selected, dict):
            saved[group] = {key: selected[key] for key in keys if key in selected}
    if isinstance(saved.get('checkpoint'), dict):
        run_id = diagnostics['checkpoint'].get('run_id')
        if isinstance(run_id, str):
            saved['checkpoint']['run_id_sha256'] = value_hash(run_id)
    receipts = diagnostics.get('after_sales_receipts', ())
    if receipts:
        saved['after_sales_receipt_counts'] = dict(Counter(
            receipt['state'] for receipt in receipts if receipt.get('state') in ('draft', 'submitted')))
    return saved


def metadata_record(record):
    """Default logs retain statuses/hashes, not user text, order IDs or tool payloads."""
    saved = {key: record[key] for key in ('recorded_at', 'policy_sha256', 'seconds', 'model_calls',
                                         'execution_limits', 'reference_at', 'timezone', 'runtime_fingerprints', 'model_configuration') if key in record}
    saved.update(recording_mode='metadata_only', user_message_sha256=value_hash(record.get('user_message')),
                 effective_policy_sha256=value_hash(record.get('effective_policy')),
                 initial_messages_sha256=value_hash(record.get('initial_messages')),
                 session_state_sha256=value_hash(record.get('session_state')))
    saved['tool_contracts_sha256'] = value_hash(record.get('tool_contracts'))
    reply = record.get('reply', {})
    saved['reply'] = {'status': reply.get('status'), 'diagnostics': metadata_diagnostics(reply.get('diagnostics', {}))}
    saved['execution_events'] = []
    for event in record.get('execution_events', []):
        summary = {key: event[key] for key in ('kind', 'attempt', 'tool', 'tool_version', 'status', 'error_type', 'retryable', 'invocation_ms',
                                              'request_sha256', 'context_projection', 'turn_start', 'bounded_adapter',
                                              'model_call', 'request_limits', 'reply_only', 'correct_no_match',
                                              'reply_correction_reason', 'reply_context_version') if key in event}
        for key in ('decision', 'arguments', 'result', 'trace'):
            if key in event:
                summary[key + '_sha256'] = value_hash(event[key])
        saved['execution_events'].append(summary)
    return saved


def redact(value, secrets=()):
    if isinstance(value, dict):
        return {key: '[REDACTED]' if re.sub(r'[-_]', '', key).lower() in
                {'apikey', 'authorization', 'password', 'accesstoken', 'refreshtoken', 'secret'}
                else redact(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            if isinstance(secret, str) and secret:
                value = value.replace(secret, '[REDACTED]')
        value = re.sub(r'(?i)\bBearer\s+[A-Za-z0-9._\-]+', 'Bearer [REDACTED]', value)
        value = re.sub(r'''(?i)\b(api[_-]?key|access[_-]?token|password|secret)(["']?\s*[:=]\s*["']?)[^\s,;"'}]+''', r'\1\2[REDACTED]', value)
    return value


def verify_recorded_requests(record, *, include_visible_tools=False, include_visible_users=False):
    """Offline request reconstruction, not model reruns or proof of answer truth."""
    if record.get('recording_mode') != 'content_with_secret_redaction':
        return {'status': 'unavailable', 'reason': 'metadata_only_has_no_replay_content'}
    if record.get('content_redacted'):
        return {'status': 'unavailable', 'reason': 'redacted_content_cannot_match_original_request_hashes'}
    policy = record.get('effective_policy')
    if not isinstance(policy, str):
        return {'status': 'unavailable', 'reason': 'no_model_context_recorded'}
    messages = list(record['initial_messages'])
    verified = tools = 0
    visible = []
    for event in record['execution_events']:
        if event['kind'] == 'model':
            visible = list(messages)
            if 'context_projection' in event:
                from omnishop.agent.catalog_context import LEGACY_PROJECTION_VERSION, PROJECTION_VERSION, project_catalog_context

                start = event.get('turn_start')
                version = event['context_projection']
                if (version not in (LEGACY_PROJECTION_VERSION, PROJECTION_VERSION) or type(start) is not int
                        or not 0 <= start < len(record['initial_messages']) or messages[start].get('role') != 'user'):
                    raise ValueError('Invalid recorded context projection')
                projected, _ = project_catalog_context(messages[start:], version=version)
                visible = [*messages[:start], *projected]
            request_policy = policy
            if event.get('reply_only') is True:
                from omnishop.agent.model import (FINAL_REPLY_CONTEXT_VERSION, NO_MATCH_CORRECTION,
                                                  REPLY_ONLY_GUIDANCE, final_reply_request)

                version = event.get('reply_context_version')
                correcting = event.get('correct_no_match') is True
                feedback = event.get('reply_correction_reason')
                if version == FINAL_REPLY_CONTEXT_VERSION:
                    request_policy, visible = final_reply_request(policy, visible, event['turn_start'],
                                                                  correct_no_match=correcting,
                                                                  error_feedback=feedback)
                elif version is None:
                    request_policy += REPLY_ONLY_GUIDANCE + (NO_MATCH_CORRECTION if correcting else '')
                else:
                    raise ValueError('Unknown recorded reply context version')
            actual = sha256(json.dumps([request_policy, visible], ensure_ascii=False).encode()).hexdigest()
            if actual != event['request_sha256']:
                raise ValueError('Recorded model request does not match its context and tool evidence')
            verified += 1
        elif event['kind'] == 'tool':
            decision, result = event['decision'], event['result']
            messages.extend([{'role': 'assistant', 'content': json.dumps(decision, ensure_ascii=False)},
                             {'role': 'tool', 'name': decision['name'], 'content': json.dumps(result, ensure_ascii=False)}])
            tools += 1
        elif event['kind'] == 'host_observation':
            messages.append(event['message'])
    result = {'status': 'verified', 'model_requests': verified, 'tool_results': tools,
              'scope': 'Recorded request context integrity only; no provider rerun or answer grading.'}
    if include_visible_tools:
        result['visible_tools'] = [{'tool': message['name'], 'result': json.loads(message['content'])}
                                   for message in visible if message['role'] == 'tool']
    if include_visible_users:
        result['visible_user_inputs'] = [message['content'] for message in visible if message['role'] == 'user']
    return result


def run_record(message, reply, state, calls, policy, seconds):
    return {"recorded_at": datetime.now(timezone.utc).isoformat(), "user_message": message,
            "reply": asdict(reply), "session_state": state, "model_calls": calls,
            "policy_sha256": sha256(policy.encode()).hexdigest(), "seconds": seconds}
