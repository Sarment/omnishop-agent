"""Per-turn admission limits and conservative transient-error classification."""

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import errno
import json
import math
import random
from time import monotonic
from urllib.error import HTTPError, URLError


_service_deadline = ContextVar('omnishop_service_deadline', default=None)


@contextmanager
def service_deadline(seconds):
    if seconds is not None and (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0):
        raise ValueError('Service deadline duration must be finite and nonnegative')
    parent = _service_deadline.get()
    deadline = monotonic() + seconds if seconds is not None else parent
    if parent is not None and deadline is not None:
        deadline = min(parent, deadline)  # A nested call cannot extend the host deadline.
    token = _service_deadline.set(deadline)
    try:
        yield
    finally:
        _service_deadline.reset(token)


def service_timeout(default):
    deadline = _service_deadline.get()
    remaining = deadline - monotonic() if deadline is not None else default
    if remaining <= 0:
        raise TimeoutError('Service deadline already elapsed')
    return min(default, remaining)


class LimitExceeded(Exception):
    def __init__(self, reason):
        self.reason = reason


@dataclass(frozen=True)
class ExecutionLimits:
    max_model_calls: int = 8
    max_tool_calls: int = 5
    max_model_attempts: int = 2
    max_read_attempts: int = 2
    max_message_bytes: int = 160000
    max_reported_tokens: int | None = None
    max_output_tokens: int = 2000
    max_seconds: float = 90

    def __post_init__(self):
        for name in ('max_model_calls', 'max_tool_calls', 'max_model_attempts', 'max_read_attempts',
                     'max_message_bytes', 'max_output_tokens'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.max_reported_tokens is not None and (
                type(self.max_reported_tokens) is not int or self.max_reported_tokens < 1):
            raise ValueError('max_reported_tokens must be None or a positive integer')
        if type(self.max_seconds) not in (int, float) or not math.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError('max_seconds must be positive and finite')


class TurnBudget:
    """Deadlines are cooperative; already-running synchronous calls are not killed.

    Reported tokens are always recorded. An explicit cap can stop later work
    once reported usage is known.
    """
    def __init__(self, limits, clock=None):
        self.limits, self.clock = limits, clock or monotonic
        self.started = self.clock()
        self.model_calls = self.tool_calls = self.reported_tokens = 0
        self.missing_usage_calls = 0

    def remaining(self):
        return max(0.0, self.limits.max_seconds - (self.clock() - self.started))

    def check(self, *, check_reported_tokens=True):
        if self.remaining() <= 0:
            raise LimitExceeded('turn_deadline')
        cap = self.limits.max_reported_tokens
        if check_reported_tokens and cap is not None and self.reported_tokens >= cap:
            raise LimitExceeded('reported_token_limit')

    def before_model(self, policy, messages):
        self.check_model(policy, messages)
        self.model_calls += 1

    def check_model(self, policy, messages):
        self.check()
        if self.model_calls >= self.limits.max_model_calls:
            raise LimitExceeded('model_call_limit')
        payload = {'messages': [{'role': 'system', 'content': policy}, *messages]}
        if len(json.dumps(payload, ensure_ascii=False).encode('utf-8')) > self.limits.max_message_bytes:
            raise LimitExceeded('model_input_bytes')

    def before_tool(self):
        self.check()
        if self.tool_calls >= self.limits.max_tool_calls:
            raise LimitExceeded('tool_call_limit')
        self.tool_calls += 1

    def observe_usage(self, metadata):
        reported = reported_token_components(metadata)
        self.reported_tokens += sum(reported.values())
        if len(reported) != 2:
            self.missing_usage_calls += 1

    def summary(self):
        return {'model_call_attempts': self.model_calls, 'tool_execution_attempts': self.tool_calls,
                'reported_tokens': self.reported_tokens, 'calls_missing_usage': self.missing_usage_calls,
                'elapsed_seconds': max(0.0, self.clock() - self.started),
                'deadline_semantics': 'cooperative_before_and_after_calls',
                'token_limit_semantics': ('accounting_only' if self.limits.max_reported_tokens is None
                                          else 'observed_usage_not_prepaid_cost_cap')}


def reported_token_components(metadata):
    return {key: metadata[key] for key in ('prompt_tokens', 'completion_tokens')
            if type(metadata.get(key)) is int and metadata[key] >= 0}


def transient_error(error):
    if isinstance(error, HTTPError):
        return error.code in {429, 500, 502, 503, 504}
    if isinstance(error, URLError):
        return transient_error(error.reason) if isinstance(error.reason, Exception) else False
    return isinstance(error, (TimeoutError, ConnectionError)) or (
        isinstance(error, OSError) and error.errno in {errno.ETIMEDOUT, errno.ECONNRESET, errno.ECONNREFUSED})


def _retry_after_seconds(error):
    if not isinstance(error, HTTPError) or not getattr(error, 'headers', None):
        return None
    raw = error.headers.get('Retry-After') if hasattr(error.headers, 'get') else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        seconds = float(raw.strip())
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def retry_delay_seconds(attempt, *, base=0.5, cap=8.0, error=None, remaining=None, rng=None):
    """Compute bounded exponential backoff with full-half jitter, respecting Retry-After and deadline."""
    if remaining is not None and remaining <= 0:
        return 0.0
    if (header_delay := _retry_after_seconds(error)) is not None:
        delay = min(cap, header_delay)
    else:
        generator = rng if rng is not None else random
        delay = min(cap, base * (2 ** max(0, attempt))) * (0.5 + 0.5 * generator.random())
    if remaining is not None:
        delay = min(delay, max(0.0, remaining * 0.5))
    return max(0.0, delay)
