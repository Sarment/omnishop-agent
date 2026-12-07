"""Bounded, evidence-derived catalog search state and structured constraint continuation."""

import json
import re

from omnishop.agent.tool_specs import valid_args


MAX_CATALOG_TASKS = 6
TASK_OBSERVATION = 'host_catalog_tasks'
_REFERENCE = re.compile(r'search_[a-f0-9]{32}')
_ASIN = re.compile(r'[A-Z0-9]{10}')
_OTHER_CONDITIONS = ('compatible_with', 'required_phrases', 'offered_item_phrases', 'category_path')
_BUDGET_CONDITIONS = ('budget_minor', 'budget_inclusive')
_STATE_FIELDS = {'reference', 'task_id', 'previous_reference', 'domain', 'conditions', 'product_ids'}


def catalog_hard_conditions(arguments):
    conditions = {}
    if 'budget_minor' in arguments:
        conditions['budget_minor'] = arguments['budget_minor']
        conditions['budget_inclusive'] = arguments.get('budget_inclusive', False)
    for key in _OTHER_CONDITIONS:
        if value := arguments.get(key):
            conditions[key] = value
    return conditions


def _reference(value):
    return isinstance(value, str) and _REFERENCE.fullmatch(value) is not None


def valid_catalog_tasks(tasks):
    if not isinstance(tasks, list) or len(tasks) > MAX_CATALOG_TASKS:
        return False
    references, roots = set(), set()
    for task in tasks:
        if not isinstance(task, dict) or task.keys() != _STATE_FIELDS:
            return False
        reference, root, previous = (task[key] for key in ('reference', 'task_id', 'previous_reference'))
        if (not _reference(reference) or not _reference(root) or (previous is not None and not _reference(previous))
                or reference in references or root in roots or previous == reference):
            return False
        conditions, products = task['conditions'], task['product_ids']
        if (not isinstance(conditions, dict) or conditions != catalog_hard_conditions(conditions)
                or not valid_args('search_catalog', {
                    'domain': task['domain'], 'query': 'validation', 'lexical_query': 'validation', **conditions})
                or not isinstance(products, list) or len(products) > 5
                or not all(isinstance(product, str) and _ASIN.fullmatch(product) for product in products)):
            return False
        references.add(reference)
        roots.add(root)
    return True


def update_catalog_tasks(previous, messages):
    """Keep the latest completed search for each continuing task."""
    latest = {task['task_id']: task for task in previous}
    for message in messages:
        if message.get('role') == 'tool' and message.get('name') == 'search_catalog':
            state = json.loads(message['content']).get('catalog_task')
            if state is not None and valid_catalog_tasks([state]):
                latest.pop(state['task_id'], None)
                latest[state['task_id']] = state
    return list(latest.values())[-MAX_CATALOG_TASKS:]


def exposed_catalog_tasks(current_messages):
    for message in current_messages:
        if message.get('role') == 'tool' and message.get('name') == TASK_OBSERVATION:
            tasks = json.loads(message['content'])['data']
            if valid_catalog_tasks(tasks):
                return {task['reference']: task for task in tasks}
    return {}


def continue_catalog_task(requested, state, user_text=None, *, allow_adjacent_domain=False):
    if state is None:
        raise ValueError('The referenced catalog search is not available in this turn.')
    if requested['domain'] != state['domain'] and (not allow_adjacent_domain or 'category_path' in state['conditions']):
        raise ValueError('Continue the catalog search in its recorded source domain.')
    effective = {key: value for key, value in requested.items() if key not in {'continue_from', 'search_task'}}
    inherited = dict(state['conditions'])
    revised = set()
    if 'budget_minor' in effective:
        revised.update(_BUDGET_CONDITIONS)
        effective.setdefault('budget_inclusive', False)
    if 'compatible_with' in effective:
        revised.add('compatible_with')
    for key in revised:
        inherited.pop(key, None)
    retained = {key: value for key, value in inherited.items() if effective.get(key) != value}
    effective.update(inherited)
    return effective, retained, revised
