"""Budgeted tool attempts driven by registry policy, without business imports."""

from copy import deepcopy
from time import monotonic

from omnishop.runtime.execution import service_deadline


class ToolAttemptRunner:
    def __init__(self, executor):
        self.executor = executor

    def run(self, name, arguments, *, access_provider, limits, budget=None, on_attempt=None):
        spec = self.executor.registry.get(name)
        if spec is None:
            return {'status': 'invalid_arguments'}
        attempts = limits.max_read_attempts if spec.retry_safe else 1
        for attempt in range(attempts):
            if budget is not None:
                budget.before_tool()
            # Resolve trusted access again for each attempt. Never capture an
            # authorization decision made before the previous handler ran.
            access = access_provider()
            started = monotonic()
            with service_deadline(budget.remaining() if budget is not None else None):
                result = self.executor.invoke(name, arguments, **access)
            retryable = spec.retry_safe and result.get('retryable') is True
            if on_attempt is not None:
                invocation_ms = round((monotonic() - started) * 1000, 2)
                on_attempt({'kind': 'tool_attempt', 'tool': name, 'tool_version': spec.version,
                            'arguments': deepcopy(arguments), 'attempt': attempt + 1,
                            'status': result['status'], 'retryable': retryable, 'invocation_ms': invocation_ms,
                            'result': deepcopy(result)})
            # Never infer retry safety from a handler's response alone. A write
            # remains single-attempt even if it erroneously asks to retry.
            if not retryable:
                return result
        # Preserve a completed tool result even when it arrives after deadline;
        # the outer loop must stop further work without losing a write receipt.
        return result
