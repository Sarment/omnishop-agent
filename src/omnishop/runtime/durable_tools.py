"""Checkpoint a tool invocation; interrupted writes are never blindly replayed."""

from copy import deepcopy
import sqlite3

from omnishop.runtime.step_store import canonical
from omnishop.runtime.artifacts import VerifiedArtifact


class CheckpointAdmissionError(OSError):
    """Checkpoint preparation failed before any handler was invoked."""


class DurableTools:
    def __init__(self, executor, store, *, artifact):
        self.executor, self.store = executor, store
        self.verified_artifact = artifact if isinstance(artifact, VerifiedArtifact) else None
        self.artifact = artifact.artifact_id if self.verified_artifact else artifact

    def execute(self, run_id, step_id, name, arguments, *, owner_id, order_read_granted, follow_read_granted=False):
        arguments = deepcopy(arguments)
        spec = self.executor.registry.get(name)
        if spec is None:
            return {'step_state': 'not_admitted', 'result': {'status': 'invalid_arguments'}}
        if not self.executor.allows(spec, owner_id=owner_id, order_read_granted=order_read_granted,
                                    follow_read_granted=follow_read_granted):
            # Replayed results are private data too, not exempt from authorization.
            return {'step_state': 'not_admitted', 'result': {'status': 'forbidden'}}
        if (not isinstance(arguments, dict) or arguments.keys() - spec.arguments.keys()
                or set(spec.required) - arguments.keys() or spec.validator(arguments) is not True):
            return {'step_state': 'not_admitted', 'result': {'status': 'invalid_arguments'}}
        if self.verified_artifact is not None:
            self.verified_artifact.check(self.executor.registry)
        plan = {'tool': name, 'declaration': spec.declaration(), 'arguments': arguments}
        try:
            self.store.prepare(run_id, step_id, owner_id, artifact=self.artifact, plan=plan)
            claimed = self.store.claim(run_id, step_id, owner_id)
        except PermissionError:
            raise
        except (OSError, sqlite3.Error) as error:
            raise CheckpointAdmissionError('Checkpoint could not admit tool execution') from error
        if claimed['state'] == 'finished':
            return {'step_state': 'finished', 'result': claimed['result'], 'replayed': True}
        if claimed['state'] != 'claimed':
            status = 'cancelled' if claimed['state'] == 'cancelled' else 'reconciliation_required'
            result = {'status': status, 'retryable': False}
            if claimed['state'] == 'blocked_by_unresolved_write':
                result['hint'] = 'This owner has an unresolved write in this checkpoint database. Use read-only inspection and host reconciliation; do not submit another write.'
            return {'step_state': claimed['state'], 'result': result,
                    'replayed': False}
        result = self.executor.invoke(name, arguments, owner_id=owner_id, order_read_granted=order_read_granted,
                                      follow_read_granted=follow_read_granted)
        try:
            canonical(result)
        except (ValueError, TypeError):
            result = (self.executor._unknown_write() if spec.effect == 'write'
                      else {'status': 'invalid_tool_result', 'retryable': False})
        try:
            self.store.finish(run_id, step_id, owner_id, claimed['claim'], result)
        except (OSError, sqlite3.Error):
            # A known backend receipt must not become a fictitious failed write
            # merely because the checkpoint could not save it.
            return {'step_state': 'running', 'result': result, 'replayed': False,
                    'checkpoint_error': 'result_not_persisted'}
        return {'step_state': 'uncertain' if result['status'] == 'write_outcome_unknown' else 'finished',
                'result': result, 'replayed': False}
