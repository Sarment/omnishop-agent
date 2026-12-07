"""Conservative local process checks for trusted-host reconciliation."""

import os
import socket


class RecoveryBlocked(ValueError):
    pass


def stopped_worker(record, step_id):
    events = [event for event in record['events'] if event['step_id'] == step_id and event['kind'] == 'step_started']
    if len(events) != 1:
        raise RecoveryBlocked('Step does not have one unambiguous worker-start record')
    return observe_stopped_worker(events[0]['payload'])


def observe_stopped_worker(worker):
    if (worker.get('worker_host') != socket.gethostname() or type(worker.get('worker_pid')) is not int
            or worker['worker_pid'] < 1):
        raise RecoveryBlocked('Legacy, remote or unknown worker identity cannot be recovered automatically')
    try:
        os.kill(worker['worker_pid'], 0)
    except ProcessLookupError:
        return {'worker_host': worker['worker_host'], 'worker_pid': worker['worker_pid'], 'observation': 'local_pid_absent'}
    except OSError as error:
        raise RecoveryBlocked('Cannot establish that the original worker stopped') from error
    # PID reuse is deliberately treated as live/unknown, never as permission to
    # repeat a write. This check is not a distributed lease or process-group kill.
    raise RecoveryBlocked('Original worker PID is still present; reconciliation refused')
