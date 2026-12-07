"""Invoke registered handlers behind a host-enforced admission boundary.

One invocation only: the caller owns retry budgets, deadlines and task state.
No shopping imports, model decisions, automatic retries or permission inference.
"""

from copy import deepcopy
from types import MappingProxyType


class ToolExecutor:
    def __init__(self, registry, handlers, *, allow_writes=True):
        if set(handlers) != set(registry.specs) or not all(callable(fn) for fn in handlers.values()):
            raise ValueError('Every registered tool needs exactly one callable handler')
        self.registry = registry
        self.handlers = MappingProxyType(dict(handlers))
        if type(allow_writes) is not bool:
            raise ValueError('allow_writes must be a trusted boolean setting')
        self.allow_writes = allow_writes

    def allows(self, spec, *, owner_id, order_read_granted, follow_read_granted=False):
        return (self.allow_writes or spec.effect == 'read') and spec.allows(
            owner_id=owner_id, order_read_granted=order_read_granted, follow_read_granted=follow_read_granted)

    def discover(self, *, owner_id, order_read_granted, follow_read_granted=False):
        return {name: spec.declaration() for name, spec in self.registry.specs.items()
                if self.allows(spec, owner_id=owner_id, order_read_granted=order_read_granted,
                               follow_read_granted=follow_read_granted)}

    @staticmethod
    def _unknown_write():
        return {'status': 'write_outcome_unknown', 'retryable': False,
                'data': {'state': 'unknown'}, 'evidence_refs': [],
                'hint': 'The write handler may have completed. Reconcile backend state before another submission.'}

    def invoke(self, name, arguments, *, owner_id, order_read_granted, follow_read_granted=False):
        spec = self.registry.get(name)
        if spec is None:
            return {'status': 'invalid_arguments'}
        if not self.allows(spec, owner_id=owner_id, order_read_granted=order_read_granted,
                           follow_read_granted=follow_read_granted):
            return {'status': 'forbidden'}
        if (not isinstance(arguments, dict) or arguments.keys() - spec.arguments.keys()
                or set(spec.required) - arguments.keys()):
            return spec.invalid_arguments(arguments)
        payload = deepcopy(arguments)
        if spec.validator(payload) is not True:
            return spec.invalid_arguments(arguments)
        try:
            result = self.handlers[name](payload)
        except PermissionError:
            return {'status': 'forbidden'}
        except OSError:
            # The adapter can classify transient transport errors explicitly.
            return self._unknown_write() if spec.effect == 'write' else {'status': 'unavailable', 'retryable': False}
        if not isinstance(result, dict) or not isinstance(result.get('status'), str) or not result['status']:
            return self._unknown_write() if spec.effect == 'write' else {'status': 'invalid_tool_result', 'retryable': False}
        return result
