"""Versioned tool declarations shared by discovery and execution policy."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping
import re


@dataclass(frozen=True)
class ToolSpec:
    name: str
    version: str
    arguments: Mapping[str, str]
    required: tuple[str, ...]
    access_scope: str
    effect: str
    retry_safe: bool
    validator: Callable[[dict], bool]
    validation_feedback: Callable[[dict], dict | None] | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', self.name):
            raise ValueError('Invalid tool name')
        if not isinstance(self.version, str) or not re.fullmatch(r'\d+\.\d+\.\d+', self.version):
            raise ValueError('Tool version must be explicit major.minor.patch')
        if self.access_scope not in {'public', 'owned_orders', 'owned_follows'} or self.effect not in {'read', 'write'}:
            raise ValueError('Unsupported tool scope or effect')
        if type(self.retry_safe) is not bool or (self.effect == 'write' and self.retry_safe):
            raise ValueError('Write tools cannot opt into automatic retry')
        if (not callable(self.validator) or not isinstance(self.arguments, Mapping)
                or self.validation_feedback is not None and not callable(self.validation_feedback)):
            raise ValueError('Tool needs argument declarations and a validator')
        if (not all(isinstance(k, str) and isinstance(v, str) and v for k, v in self.arguments.items())
                or not isinstance(self.required, tuple) or not set(self.required) <= self.arguments.keys()):
            raise ValueError('Invalid required arguments or descriptions')
        object.__setattr__(self, 'arguments', MappingProxyType(dict(self.arguments)))

    def invalid_arguments(self, arguments):
        feedback = self.validation_feedback(arguments) if self.validation_feedback else None
        return {'status': 'invalid_arguments'} | ({'error': feedback} if feedback else {})

    def allows(self, *, owner_id, order_read_granted, follow_read_granted=False):
        grant = follow_read_granted if self.access_scope == 'owned_follows' else order_read_granted
        return self.access_scope == 'public' or (isinstance(owner_id, str) and bool(owner_id.strip()) and grant is True)

    def declaration(self):
        return {'version': self.version, 'arguments': dict(self.arguments), 'required': self.required,
                'access_scope': self.access_scope, 'effect': self.effect, 'retry_safe': self.retry_safe}


class ToolRegistry:
    def __init__(self, specs):
        registered = {}
        for spec in specs:
            if not isinstance(spec, ToolSpec) or spec.name in registered:
                raise ValueError('Only unique ToolSpec entries can be registered')
            registered[spec.name] = spec
        self.specs = MappingProxyType(registered)

    def get(self, name):
        return self.specs.get(name) if isinstance(name, str) else None

    def discover(self, *, owner_id, order_read_granted, follow_read_granted=False):
        return {name: spec.declaration() for name, spec in self.specs.items()
                if spec.allows(owner_id=owner_id, order_read_granted=order_read_granted, follow_read_granted=follow_read_granted)}
