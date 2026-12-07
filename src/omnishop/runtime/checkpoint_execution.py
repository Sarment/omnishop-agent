"""Per-turn host adapter for tool checkpoints and final reply receipts."""

import sqlite3
from time import monotonic, time

from omnishop.runtime.artifacts import ArtifactMismatch
from omnishop.runtime.durable_tools import CheckpointAdmissionError, DurableTools
from omnishop.runtime.step_store import RunCancelled, StepConflict


class CheckpointExecution:
    def __init__(self, executor, store, artifact, *, recovery_bindings=None):
        self.registry = executor.registry
        self.engine = DurableTools(executor, store, artifact=artifact)
        self.store, self.artifact = store, artifact
        self.run_id = None
        self.owner = None
        self.sequence = 0
        self.storage_error = None
        self.recovery_bindings = recovery_bindings

    def start(self, owner_id, *, input_sha256, limits, resume_binding=None, remaining=None):
        try:
            options = {'recovery_bindings': self.recovery_bindings, 'input_sha256': input_sha256,
                       'model_limits': {'max_model_calls': limits.max_model_calls,
                                        'max_reported_tokens': limits.max_reported_tokens}}
            if resume_binding is not None:
                options['resume_window'] = {'monotonic': monotonic(), 'wall': time(), 'duration': remaining,
                                            'binding': resume_binding}
            self.run_id = self.store.create_run(owner_id, artifact=self.artifact.artifact_id, **options)
        except (OSError, sqlite3.Error, ValueError):
            self.storage_error = 'checkpoint_storage_unavailable'
            return False
        self.owner = owner_id
        return True

    def resume(self, run_id, owner_id, binding, *, observe_confirmation=None):
        state = self.store.claim_continuation(run_id, owner_id, artifact=self.artifact.artifact_id, binding=binding,
                                              observe_confirmation=observe_confirmation)
        self.run_id, self.owner, self.sequence = run_id, owner_id, state['step_count']
        return state

    def save_continuation(self, frame, *, confirmation=None):
        options = {'confirmation': confirmation} if confirmation is not None else {}
        return self.store.save_continuation(self.run_id, self.owner, frame, **options)

    def finish_turn(self, reply):
        try:
            stored = self.store.finish_turn(self.run_id, self.owner, reply)
        except (OSError, sqlite3.Error, ValueError, TypeError):
            return 'reply_not_persisted', reply
        return 'reply_recorded', stored

    def check_model_admission(self):
        try:
            state = self.store.run_state(self.run_id, self.owner)
        except (OSError, sqlite3.Error) as error:
            raise CheckpointAdmissionError('Checkpoint model admission state unavailable') from error
        if state == 'cancelled':
            raise RunCancelled()
        if state != 'active':
            raise CheckpointAdmissionError('Run no longer admits model work')

    def admit_model_attempt(self, request_sha256):
        try:
            return self.store.admit_model_attempt(self.run_id, self.owner, request_sha256)
        except RunCancelled:
            raise
        except (OSError, sqlite3.Error, ValueError, KeyError) as error:
            self.storage_error = 'model_attempt_not_admitted'
            raise CheckpointAdmissionError('Checkpoint model attempt could not be admitted') from error

    def finish_model_attempt(self, ordinal, *, status, metadata):
        try:
            self.store.finish_model_attempt(self.run_id, self.owner, ordinal, status=status, metadata=metadata)
        except (OSError, sqlite3.Error, ValueError, KeyError) as error:
            self.storage_error = 'model_receipt_not_persisted'
            raise CheckpointAdmissionError('Checkpoint model attempt receipt could not be saved') from error

    def invoke(self, name, arguments, *, owner_id, order_read_granted, follow_read_granted=False):
        if self.storage_error:
            return {'status': 'unavailable', 'retryable': False,
                    'hint': 'Checkpoint storage failed; no further tool calls are admitted in this turn.'}
        spec = self.registry.get(name)
        if spec is None:
            return {'status': 'invalid_arguments'}
        if not self.engine.executor.allows(spec, owner_id=owner_id, order_read_granted=order_read_granted,
                                           follow_read_granted=follow_read_granted):
            return {'status': 'forbidden'}
        try:
            if self.owner != owner_id:
                return {'status': 'forbidden'}
            self.sequence += 1
            outcome = self.engine.execute(self.run_id, f'attempt-{self.sequence:06d}', name, arguments,
                                          owner_id=owner_id, order_read_granted=order_read_granted,
                                          follow_read_granted=follow_read_granted)
        except ArtifactMismatch:
            return {'status': 'unavailable', 'retryable': False, 'hint': 'Runtime artifact inputs changed; stop and verify the selected version.'}
        except PermissionError:
            return {'status': 'forbidden'}
        except StepConflict:
            try:
                self.check_model_admission()
            except RunCancelled:
                return {'status': 'cancelled', 'retryable': False, 'hint': 'Host cancelled this tool run.'}
            except CheckpointAdmissionError:
                pass
            self.storage_error = 'checkpoint_state_conflict'
            return {'status': 'unavailable', 'retryable': False, 'hint': 'Checkpoint state changed; stop and inspect the run.'}
        except CheckpointAdmissionError:
            self.storage_error = 'checkpoint_storage_unavailable'
            return {'status': 'unavailable', 'retryable': False, 'hint': 'Tool checkpoint could not be prepared; no tool was started.'}
        if outcome.get('checkpoint_error'):
            self.storage_error = outcome['checkpoint_error']
        return outcome['result']

    def summary(self):
        return {'run_id': self.run_id, 'artifact_id': self.artifact.artifact_id,
                'tool_attempts': self.sequence, 'storage_error': self.storage_error,
                'scope': 'tool_checkpoints_and_turn_reply_receipt'}
