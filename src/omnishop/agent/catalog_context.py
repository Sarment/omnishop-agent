"""Model-only view of current-turn shopping evidence; raw tool results stay in the trace."""

import json


EXCERPT_BYTES = 12_000
LEGACY_PROJECTION_VERSION = 'catalog-context-v1'
PROJECTION_VERSION = 'shopping-context-v2'


def money_display(fields):
    amounts = {}
    for field, value in fields.items():
        if field.endswith('_minor') and type(value) is int:
            units, cents = divmod(abs(value), 100)
            sign = '-' if value < 0 else ''
            amounts[field.removesuffix('_minor')] = f'{sign}${units:,}.{cents:02d}'
    return amounts


def attach_money_displays(obj):
    """Non-mutating walk that adds human-readable USD `display_amounts` beside integer `*_minor` fields."""
    if isinstance(obj, list):
        return [attach_money_displays(item) for item in obj]
    if isinstance(obj, dict):
        out = {key: attach_money_displays(value) for key, value in obj.items()}
        display = money_display(obj)
        if display and 'display_amounts' not in out:
            out['display_amounts'] = display
        return out
    return obj


_MONEY_VIEW_TOOLS = frozenset({
    'check_after_sales', 'draft_after_sales', 'submit_after_sales',
    'list_after_sales_requests', 'get_after_sales_request',
    'get_order_details', 'search_orders', 'get_price_history',
})


def order_analysis_view(result):
    data = {key: value for key, value in result['data'].items() if key != 'evidence_refs'}
    display = money_display(data)
    if display:
        data['display_amounts'] = display
    if 'rows' in data:
        data['rows'] = {label: row | {'display_amounts': money_display(row)} for label, row in data['rows'].items()}
    if display or 'rows' in data:
        data['currency'] = 'USD'

    # Keep references for exact orders already shown in an extrema report.
    sources = set(result['evidence_refs'])
    match_refs = [f"order:{row['order_id']}:summary" for row in data.get('orders', [])]
    refs = [result['analysis_evidence_ref'], *(ref for ref in match_refs if ref in sources)]
    return {**result, 'data': data, 'evidence_refs': refs}


def project_catalog_context(turn, *, max_excerpt_bytes=EXCERPT_BYTES, version=PROJECTION_VERSION):
    from omnishop.agent.shopping_tools import product_refs

    projected = list(turn)
    results = {}
    latest_search = set()
    pending = []
    refs = set()
    for index in reversed(range(len(turn))):
        message = turn[index]
        if message['role'] != 'tool':
            continue
        result = json.loads(message['content'])
        name = message['name']
        if (version == PROJECTION_VERSION and name == 'analyze_orders'
                and result['status'] == 'ok' and 'analysis_evidence_ref' in result):
            result = order_analysis_view(result)
            projected[index] = message | {'content': json.dumps(result, ensure_ascii=False)}
        elif (version == PROJECTION_VERSION and name in _MONEY_VIEW_TOOLS
              and result.get('status') in {'ok', 'ineligible', 'pending_confirmation'} and 'data' in result):
            result = result | {'data': attach_money_displays(result['data'])}
            projected[index] = message | {'content': json.dumps(result, ensure_ascii=False)}
        if name == 'search_catalog' and result['status'] == 'ok' and 'search_conditions' in result:
            task = result['search_conditions']['search_task']
            if task in latest_search:
                result = {'status': 'superseded', 'evidence_refs': [],
                          'hint': 'See the more recent successful search for this task.'}
                projected[index] = message | {'content': json.dumps(result)}
                continue
            latest_search.add(task)
        if name not in {'search_catalog', 'get_product_evidence'} or result['status'] != 'ok':
            refs.update(result.get('evidence_refs', []))
            continue
        results[index] = result
        for card_index, card in enumerate(result['data']):
            if 'evidence_selection' not in card:
                # Explicit conflict observations stay together.
                continue
            for rank, item in enumerate(card['evidence']):
                priority = (not item.get('mandatory', False), -index, rank, card_index)
                pending.append((priority, item, card))
            card['evidence'] = []

    used = 0
    sent = set()
    for _, item, card in sorted(pending, key=lambda row: row[0]):
        key = (card['product_id'], item['field'], item['source_sha256'], item['source_start'], item['source_end'])
        if key in sent:
            card['evidence_selection']['excerpt_also_visible'] = True
            continue
        # Each item is a JSON object encoded again in the tool message content.
        size = len(json.dumps(json.dumps(item, ensure_ascii=False), ensure_ascii=False).encode('utf-8'))
        if used + size > max_excerpt_bytes:
            selection = card['evidence_selection']
            selection['excerpts_omitted_for_context'] = selection.get('excerpts_omitted_for_context', 0) + 1
            if item.get('mandatory'):
                selection['mandatory_excerpt_omitted'] = True
            continue
        used += size
        sent.add(key)
        card['evidence'].append(item)

    for index, result in results.items():
        result['evidence_refs'] = list(dict.fromkeys(ref for card in result['data'] for ref in product_refs(card)))
        refs.update(result['evidence_refs'])
        projected[index] = turn[index] | {'content': json.dumps(result, ensure_ascii=False)}
    return projected, refs
