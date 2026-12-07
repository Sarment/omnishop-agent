"""Admit a contiguous suffix of complete accepted turns; never crop evidence."""

from copy import deepcopy
from dataclasses import dataclass
import json


class ContextTooLarge(ValueError):
    pass


@dataclass(frozen=True)
class ContextSelection:
    policy: str
    messages: list
    evidence_refs: frozenset
    omitted_turns: int
    retained_turns: int
    request_bytes: int


def unresolved_write(turn):
    for message in turn['messages']:
        if message.get('role') == 'tool':
            result = json.loads(message['content'])
            if isinstance(result, dict) and result.get('status') == 'write_outcome_unknown':
                return True
    return False


def select_history(policy, history, current_messages, *, max_bytes):
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError('Context size must be a positive byte limit')
    # An uncertain write cannot disappear simply to make a request fit. Keep
    # the suffix starting with its earliest visible observation, or stop.
    required = next((index for index, turn in enumerate(history) if unresolved_write(turn)), len(history))
    for omitted in range(required + 1):
        selected = history[omitted:]
        header = {'omitted_accepted_turns': omitted, 'retained_accepted_turns': len(selected),
                  'selection': 'contiguous_recent_complete_turns_no_text_truncation'}
        effective = policy + '\nHistory context selection:\n' + json.dumps(header, ensure_ascii=False)
        messages = [message for turn in selected for message in turn['messages']]
        payload = {'messages': [{'role': 'system', 'content': effective}, *messages, *current_messages]}
        size = len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        if size <= max_bytes:
            return ContextSelection(effective, deepcopy(messages),
                frozenset(ref for turn in selected for ref in turn['refs']), omitted, len(selected), size)
    raise ContextTooLarge('Current input or pinned write context cannot fit without truncation')
