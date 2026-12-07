"""Shopping-specific tool contracts and validators, adapted to runtime protocols."""

import re
from datetime import date
from functools import partial

from omnishop.agent.tools import ORDER_PERIODS, ORDER_SEARCH_DATE_BASES, valid_named_order_month
from omnishop.runtime.tool_registry import ToolRegistry, ToolSpec

ORDER_STATUSES = {"placed", "shipped", "delivered", "cancelled"}
ORDER_ANALYSES = {'spend_by_month', 'cash_flow_by_month', 'category_spend', 'order_extrema', 'average_order', 'purchase_summary'}
ORDER_EXTREMA = {'highest_checkout', 'lowest_checkout', 'highest_net', 'lowest_net', 'earliest_order',
                 'latest_order', 'earliest_delivery', 'latest_delivery'}

OFFER_ARGUMENT = 'optional list of 1–4 literal alternative names for the item that must be sold or included'
ORDER_PERIOD_ARGUMENT = ('Optional previous_calendar_year or previous_calendar_month; for a named month without a year, '
                         'send {"month": 10, "part": "late"} with month 1–12 and optional part early, mid or late. '
                         'Omit start/end when period is used.')
TOOL_CONTRACTS = {
    'list_after_sales_requests': ({'offset': 'optional nonnegative offset, default 0; use next_offset',
                                   'limit': 'optional result count, 1–5, default 3'}, ()),
    'get_after_sales_request': ({'draft_id': 'exact owned draft/request ID; read status after a timeout without resubmitting'}, ('draft_id',)),
    'get_order_details': ({'order_id': 'exact owned order ID obtained from order lookup'}, ('order_id',)),
    'read_product_field': ({'reference': 'one known ASIN or Amazon US link',
                            'field': 'exact source field from evidence, such as description.0 or attributes.2',
                            'start': 'optional character offset, default 0; use next_start/previous_start for paging',
                            'expected_source_sha256': 'source_sha256 from a prior evidence page; required when start is greater than zero',
                            'max_chars': 'optional page size, 1–12000 characters, default 6000'},
                           ('reference', 'field')),
    "check_after_sales": ({"order_id": "exact owned order ID", "line_no": "positive order line number",
                            "action": "return, exchange, or price_protection"}, ("order_id", "line_no", "action")),
    "draft_after_sales": ({"order_id": "exact owned order ID", "line_no": "positive order line number",
                            "action": "return, exchange, or price_protection", "reason": "user-provided reason for this request"},
                           ("order_id", "line_no", "action", "reason")),
    "submit_after_sales": ({"draft_id": "previously shown draft approved in trusted user UI"}, ("draft_id",)),
    "search_buying_knowledge": ({
        "query": "short English query about a buying principle, specification, standard or model identity",
        "topic": "optional exact topic from runtime knowledge_inventory; omit if unsure",
        "limit": "optional result count, 1–5, default 3",
    }, ("query",)),
    "verify_product_requirements": ({
        "reference": "one ASIN or Amazon US link",
        "compatible_with": "optional exact compatibility model or code",
        "required_phrases": "optional list of up to 4 mandatory literal features",
        "offered_item_phrases": OFFER_ARGUMENT,
        "budget_minor": "optional USD maximum in cents", "budget_inclusive": "optional boolean, default false",
    }, ("reference",)),
    "get_products": ({"references": "up to 4 ASINs or Amazon US links"},
                     ("references",)),
    "search_catalog": ({
        "query": "concise English semantic description of the target and intended use",
        "lexical_query": "short English product terms, brands, verbatim models and meaningful specs for BM25",
        "domain": "catalog source domain", "category": "optional observed catalog category label; omit if unknown",
        "category_path": "optional exact consecutive catalog category labels ending at the leaf, in observed order; omit if unknown",
        "compatible_with": "optional exact model or compatibility code",
        "required_phrases": "optional list of up to 4 explicitly required phrases",
        "offered_item_phrases": OFFER_ARGUMENT,
        "evidence_topics": "optional list of up to 4 short catalog feature phrases to look up for each result; does not filter products",
        "budget_minor": "optional USD maximum in cents", "budget_inclusive": "optional boolean, default false",
        "limit": "optional result count, 1–5, default 3",
        "search_task": "optional stable slug for distinct items in a multi-item request; reuse it on retries",
        "continue_from": "optional exact reference from host_catalog_tasks for a follow-up on that same item and domain",
    }, ("query", "lexical_query", "domain")),
    "get_product_evidence": ({"reference": "one ASIN or Amazon US link", "question": "short English evidence question; include exact model or specification terms",
                              "evidence_topics": "optional list of up to 4 short English feature phrases; focus on the missing facts"},
                             ("reference", "question")),
    'get_price_history': ({'reference': 'one known ASIN or Amazon US link',
                           'start': 'optional inclusive local date', 'end': 'optional exclusive local date',
                           'seller_id': 'optional exact seller ID from a synthetic offer',
                           'variant_id': 'optional exact variant ID from a synthetic offer',
                           'series_limit': 'optional 2–12 observed points per offer; omit for lowest/latest only'}, ('reference',)),
    'list_store_arrivals': ({'store': 'exact store ID, full store name, or its short name without Demo Store',
                             'start': 'optional inclusive local date (default recent 7 calendar days)',
                             'end': 'optional exclusive local date', 'limit': 'optional result count, 1–5'}, ('store',)),
    'list_followed_store_arrivals': ({'start': 'optional inclusive local date (default recent 7 calendar days)',
                                      'end': 'optional exclusive local date', 'limit': 'optional result count, 1–5'}, ()),
    "search_orders": ({
        "period": ORDER_PERIOD_ARGUMENT,
        "start": "optional inclusive local date, YYYY-MM-DD", "end": "optional exclusive local date, YYYY-MM-DD",
        "date_basis": "optional: delivered_at for arrived, received, or delivered dates; ordered_at for purchase dates (default). The date bounds and sort use this event.",
        "statuses": "optional list: placed, shipped, delivered, cancelled",
        "oldest_first": "optional boolean, default false",
        "offset": "optional nonnegative order offset, default 0; use next_offset and keep the same filters",
        "category": "optional catalog category label such as Tablets; omit unless known",
        "item_query": "optional short English product description such as green curtains or a model code; terms must match the same item title or category labels",
        "product_reference": "optional exact ASIN or Amazon US product link to match purchased lines",
        "limit": "optional result count, 1–5, default 3",
    }, ()),
    "analyze_orders": ({
        "analysis": "spend_by_month, cash_flow_by_month, category_spend, order_extrema, average_order, purchase_summary",
        "period": ORDER_PERIOD_ARGUMENT,
        "start": "optional inclusive local date, YYYY-MM-DD", "end": "optional exclusive local date, YYYY-MM-DD",
        "criterion": "required only for order_extrema: highest_checkout, lowest_checkout, highest_net, lowest_net, earliest_order, latest_order, earliest_delivery, latest_delivery",
        "population": "order_extrema only: completed (default), or non_cancelled to include placed/shipped/delivered for placement-time or amount extrema",
    }, ("analysis",)),
}

def order_argument_error(name, arguments):
    def issue(field, code, hint):
        return {'field': field, 'code': code, 'hint': hint}

    if not isinstance(arguments, dict):
        return issue('arguments', 'invalid_type', 'Send a JSON object of tool arguments.')
    if arguments.keys() - TOOL_CONTRACTS[name][0].keys():
        return issue('arguments', 'unknown_field', 'Use only the fields in the tool definition. The session supplies the account.')
    if 'date_basis' in arguments and (not isinstance(arguments['date_basis'], str)
                                      or arguments['date_basis'] not in ORDER_SEARCH_DATE_BASES):
        return issue('date_basis', 'invalid_value', 'Use delivered_at for delivery dates or ordered_at for purchase dates.')
    if 'period' in arguments:
        if 'start' in arguments or 'end' in arguments:
            return issue('period', 'conflicting_fields', 'Send period alone, or send explicit start and end dates.')
        period = arguments['period']
        if not (isinstance(period, str) and period in ORDER_PERIODS or valid_named_order_month(period)):
            return issue('period', 'invalid_value', ORDER_PERIOD_ARGUMENT)
    first, last = None, None
    for field in ('start', 'end'):
        if field not in arguments:
            continue
        try:
            bound = date.fromisoformat(arguments[field])
        except (TypeError, ValueError):
            return issue(field, 'invalid_date', 'Use a local calendar date in YYYY-MM-DD format.')
        if field == 'start':
            first = bound
        else:
            last = bound
    if first and last and first >= last:
        return issue('end', 'invalid_range', 'End is exclusive and must be later than start.')
    if name == 'analyze_orders':
        analysis = arguments.get('analysis')
        if 'analysis' not in arguments:
            return issue('analysis', 'required', 'Select an analysis from the tool definition.')
        if not isinstance(analysis, str) or analysis not in ORDER_ANALYSES:
            return issue('analysis', 'invalid_value', 'Use an exact analysis value from the tool definition.')
        if analysis == 'order_extrema' and 'criterion' not in arguments:
            return issue('criterion', 'required', 'Select an order_extrema criterion, such as earliest_order for placement time or earliest_delivery for arrival.')
        if analysis == 'order_extrema':
            criterion = arguments['criterion']
            if not isinstance(criterion, str) or criterion not in ORDER_EXTREMA:
                return issue('criterion', 'invalid_value', 'Use an exact criterion from the tool definition.')
            if 'population' in arguments and arguments['population'] not in ('completed', 'non_cancelled'):
                return issue('population', 'invalid_value', 'Use completed or non_cancelled.')
        if analysis != 'order_extrema':
            for field in ('criterion', 'population'):
                if field in arguments:
                    return issue(field, 'unsupported_combination', f'Omit {field} unless analysis is order_extrema.')
        if arguments.get('population') == 'non_cancelled' and arguments.get('criterion') in ('earliest_delivery', 'latest_delivery'):
            return issue('population', 'unsupported_combination', 'Use completed for delivery-time extrema, or omit population.')
    return None


def validate_shopping_args(name, arguments):
    if name not in TOOL_CONTRACTS or not isinstance(arguments, dict):
        return False
    fields, required = TOOL_CONTRACTS[name]
    if arguments.keys() - fields.keys() or set(required) - arguments.keys():
        return False
    if name in {'search_orders', 'analyze_orders'} and order_argument_error(name, arguments) is not None:
        return False
    for key, value in arguments.items():
        if key == "period":
            continue  # Validated by order_argument_error, including its date-field conflicts.
        if key in {"references", "required_phrases", "statuses"}:
            if (not isinstance(value, list) or len(value) > 4
                    or not all(isinstance(item, str) and item.strip() and len(item) <= 500 for item in value)):
                return False
            if key == "statuses" and not set(value) <= ORDER_STATUSES:
                return False
            if key == "references" and not value:
                return False
        elif key == 'category_path':
            if (not isinstance(value, list) or not 1 <= len(value) <= 8
                    or not all(isinstance(label, str) and label.strip() == label and 0 < len(label) <= 120
                               for label in value)):
                return False
        elif key in {'evidence_topics', 'offered_item_phrases'}:
            if (not isinstance(value, list) or len(value) > 4
                    or (key == 'offered_item_phrases' and not value)
                    or not all(isinstance(item, str) and item.strip() and len(item) <= 80 for item in value)):
                return False
        elif key in {"budget_inclusive", "oldest_first"}:
            if type(value) is not bool:
                return False
        elif key == "line_no":
            if type(value) is not int or value < 1:
                return False
        elif key == 'series_limit':
            if type(value) is not int or not 2 <= value <= 12:
                return False
        elif name in {'search_orders', 'list_after_sales_requests'} and key == 'offset':
            if type(value) is not int or value < 0:
                return False
        elif name == 'read_product_field' and key in {'start', 'max_chars'}:
            if type(value) is not int or not (value >= 0 if key == 'start' else 1 <= value <= 12000):
                return False
        elif key in {"limit", "budget_minor"}:
            if type(value) is not int or not (1 <= value <= 5 if key == "limit" else value >= 0):
                return False
        elif not isinstance(value, str) or not value.strip() or len(value) > 500:
            return False
        elif key == "action" and value not in {"return", "exchange", "price_protection"}:
            return False
        elif key == "search_task" and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", value):
            return False
        elif key == 'continue_from' and not re.fullmatch(r'search_[a-f0-9]{32}', value):
            return False
        elif key == 'expected_source_sha256' and not re.fullmatch(r'[0-9a-f]{64}', value):
            return False
    if name == 'read_product_field' and arguments.get('start', 0) > 0 and 'expected_source_sha256' not in arguments:
        return False
    return True



_PRIVATE = {'list_after_sales_requests', 'search_orders', 'get_order_details', 'analyze_orders', 'check_after_sales',
            'draft_after_sales', 'submit_after_sales', 'get_after_sales_request'}
_WRITES = {'draft_after_sales', 'submit_after_sales'}
_VERSIONS = {'analyze_orders': '2.2.0', 'search_orders': '1.4.0', 'search_catalog': '2.0.0', 'verify_product_requirements': '2.0.0',
             'get_product_evidence': '1.3.0', 'get_price_history': '1.1.0', 'get_order_details': '1.1.0',
             'read_product_field': '1.1.0', 'get_products': '2.0.0', 'check_after_sales': '1.3.0',
             'draft_after_sales': '2.1.0', 'submit_after_sales': '2.1.0',
             'get_after_sales_request': '2.0.0', 'list_after_sales_requests': '2.0.0', 'list_store_arrivals': '1.1.0'}
TOOL_REGISTRY = ToolRegistry(
    ToolSpec(name=name, version=_VERSIONS.get(name, '1.0.0'),
             arguments=fields, required=tuple(required),
             access_scope='owned_orders' if name in _PRIVATE else 'owned_follows' if name == 'list_followed_store_arrivals' else 'public',
             effect='write' if name in _WRITES else 'read', retry_safe=name not in _WRITES,
             validator=partial(validate_shopping_args, name),
             validation_feedback=partial(order_argument_error, name) if name in {'search_orders', 'analyze_orders'} else None)
    for name, (fields, required) in TOOL_CONTRACTS.items())


def valid_args(name, arguments):
    spec = TOOL_REGISTRY.get(name)
    return spec is not None and spec.validator(arguments)
