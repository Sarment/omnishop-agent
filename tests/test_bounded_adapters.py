import io
import json

import numpy as np
import pytest
import requests

from omnishop.agent.execution import service_deadline
from omnishop.agent.model import GLMDecisionModel
from omnishop.retrieval.qwen_query import QwenQueryEncoder


def test_glm_receives_remaining_timeout_and_output_limit_without_network(monkeypatch):
    from omnishop.agent import model as module
    observed = {}

    def response(request, timeout):
        observed.update(timeout=timeout, payload=json.loads(request.data))
        return io.StringIO(json.dumps({'usage': {'prompt_tokens': 5, 'completion_tokens': 3},
                                      'choices': [{'finish_reason': 'stop', 'message': {'content': '{"action":"reply"}'}}]}))

    monkeypatch.setattr(module, 'urlopen', response)
    model = GLMDecisionModel('fake-key-not-a-real-credential', timeout=60)
    model.decide_bounded('policy', [{'role': 'user', 'content': 'hello'}], timeout=1.25, max_output_tokens=17)
    assert observed['timeout'] == 1.25
    assert observed['payload']['max_tokens'] == 17
    assert model.usage == {'requests': 1, 'prompt_tokens': 5, 'completion_tokens': 3,
                           'requests_with_incomplete_usage': 0}


def test_embedding_request_uses_turn_deadline_and_normalizes_transport_errors(monkeypatch):
    observed = []

    def post(*args, **kwargs):
        observed.append(kwargs['timeout'])
        raise requests.Timeout('sensitive provider response')

    monkeypatch.setattr(requests, 'post', post)
    encoder = QwenQueryEncoder(timeout=180)
    with service_deadline(0.5):
        with pytest.raises(TimeoutError, match='Local embedding'):
            encoder.encode('query')
    assert 0 < observed[0] <= 0.5
    with pytest.raises(TimeoutError):
        encoder.encode('query')
    assert observed[1] == 180  # Context variable resets outside the turn.


def test_every_registered_tool_is_named_in_the_system_policy():
    import re
    from omnishop.agent.harness import TOOL_CONTRACTS
    from omnishop.agent.model import POLICY
    documented = set(re.findall(r'^- ([a-z_]+):', POLICY, flags=re.MULTILINE))
    assert documented == set(TOOL_CONTRACTS)
