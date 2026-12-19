"""Shopping handlers and response semantics, independent of the model loop.

Use through the registered ToolExecutor. Domain backends still recheck ownership.
"""

from hashlib import sha256
import json
import sqlite3

from omnishop.agent.catalog_context import attach_money_displays
from omnishop.agent.evidence import EvidenceMismatch, FieldVersionMismatch, field_page
from omnishop.agent.evidence_selection import focused_card
from omnishop.agent.execution import transient_error
from omnishop.agent.knowledge import search_buying_knowledge
from omnishop.agent.product_identity import identity_conflicts
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.agent.tools import (OrderDataUnavailable, phrase_in, product_card, product_id, quote,
                                  verify_product_requirements, order_report_context, local_order_dates, resolve_order_period)
from omnishop.pricing import compare_catalog_pair
from omnishop.retrieval.bm25 import tokenize


def order_item_singular(word):
    """Normalize common English noun inflections without touching mixed model identifiers."""
    if len(word) < 4 or not (word.isascii() and word.isalpha()):
        return word
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith(('ches', 'shes', 'sses', 'xes', 'zzes')):
        return word[:-2]
    if word.endswith('s') and not word.endswith(('ss', 'us', 'is')):
        return word[:-1]
    return word


def product_refs(card):
    asin = card["product_id"]
    refs = [f"silver:{asin}:title"] if card["title"] else []
    refs.extend(f"silver:{asin}:{item['field']}" for item in card["evidence"])
    if card.get('price_evidence_ref'):
        refs.append(card['price_evidence_ref'])
    elif card["price"] is not None:
        # Archived catalog cards predate explicit price references.
        refs.append(f"silver:{asin}:price")
    rating = card.get('rating_summary', {})
    for field in ('average_rating', 'rating_number'):
        if rating.get(field) is not None:
            refs.append(f'silver:{asin}:{field}')
    return list(dict.fromkeys(refs))


def after_sales_tool_view(data):
    """Keep actual host times together and attach readable USD amounts beside *_minor cents."""
    keys = {'observed_at', 'confirmed_at', 'submitted_at', 'confirmation_expires_at'}
    timestamps = {key: value for key, value in data.items() if key in keys}
    view = {key: value for key, value in data.items() if key not in keys}
    if timestamps:
        view['host_operation_timing'] = {'clock': 'actual_host_clock_for_confirmation_and_receipts', **timestamps}
    if isinstance(view.get('item_snapshot'), dict):
        view['item_snapshot'] = attach_money_displays(view['item_snapshot'])
    if isinstance(view.get('comparison'), dict):
        view['comparison'] = attach_money_displays(view['comparison'])
    if isinstance(view.get('requests'), list):
        view['requests'] = [after_sales_tool_view(row) for row in view['requests']]
    return view


class ShoppingTools:
    def __init__(self, catalog, orders, access, *, after_sales=None, knowledge_search=search_buying_knowledge,
                 knowledge_review=None, approved_draft=None, price_history=None, store_arrivals=None):
        self.catalog, self.orders, self.access = catalog, orders, access
        self.after_sales, self.knowledge_search = after_sales, knowledge_search
        self.knowledge_review = knowledge_review
        self.approved_draft = approved_draft
        self.price_history = price_history
        self.store_arrivals = store_arrivals

    def execute(self, name, arguments):
        spec = TOOL_REGISTRY.get(name)
        if spec is None:
            return {'status': 'invalid_arguments'}
        details = {}
        try:
            if name in {'search_orders', 'analyze_orders'} and 'period' in arguments:
                if 'start' in arguments or 'end' in arguments:
                    raise ValueError('Use period or explicit dates')
                period = arguments['period']
                bounds = resolve_order_period(self.access, period)
                arguments = {key: value for key, value in arguments.items() if key != 'period'} | bounds
                details['resolved_period'] = {'period': period, **bounds}
            if name == 'read_product_field':
                if arguments.get('start', 0) > 0 and not arguments.get('expected_source_sha256'):
                    raise ValueError('Continuation requires the previous source field hash')
                asin = product_id(arguments['reference'])
                row = self.catalog.get_products([asin]).get(asin)
                options = {key: value for key, value in arguments.items() if key != 'reference'}
                data = [product_card(row, [field_page(row, **options)])] if row else []
            elif name == "get_products":
                ids = tuple(dict.fromkeys(product_id(reference) for reference in arguments["references"]))
                rows = self.catalog.get_products(ids)
                data = []
                for asin in ids:
                    if asin in rows:
                        row = rows[asin]
                        title = row.get("title")
                        data.append(product_card(row, [quote(asin, "title", title)] if title else []))
                details["missing_product_ids"] = [asin for asin in ids if asin not in rows]
                if len(ids) == 2 and (comparison := compare_catalog_pair(data)) is not None:
                    details['price_comparison'] = comparison
            elif name == "search_catalog":
                data = self.catalog.search_catalog(**({'evidence_topics': []} | arguments), retrieval_details=details)
                if arguments.get("category_path"):
                    details["category_scope"] = {"source_domain": arguments["domain"],
                        "leaf_path": arguments["category_path"], "evidence": "catalog_taxonomy"}
                if not data and arguments.get("category_path"):
                    details["hint"] = ("This search found no listing under the specified catalog path that "
                                       "also passed the other constraints.")
                elif not data and arguments.get("category"):
                    details["hint"] = ("Category is matched against catalog labels. If inferred, retry without it "
                                       "and retain the user's budget, compatibility and mandatory features.")
                elif not data and (arguments.get("required_phrases") or arguments.get("offered_item_phrases")):
                    details["hint"] = ("Strict required_phrases or offered_item_phrases matched nothing here. "
                                       "Relax long phrases to 1-2 short brand/model terms or retry without them "
                                       "while retaining budget and domain.")
                elif not data:
                    details["hint"] = ("No match in this domain/query. Broaden lexical_query or verify whether "
                                       "the product belongs to a sibling catalog domain before concluding no match.")
                if arguments.get('offered_item_phrases'):
                    details['offered_item_scope'] = {'alternatives': arguments['offered_item_phrases'],
                                                     'basis': 'listed item or explicit package contents'}
            elif name == "get_product_evidence":
                asin = product_id(arguments["reference"])
                row = self.catalog.get_products([asin]).get(asin)
                question = arguments['question']
                conflicts = identity_conflicts(row, question, include_label_question=True) if row else []
                data = []
                if conflicts:
                    data = [product_card(row, conflicts) | {'identity_status': 'conflicting_listing_identifiers'}]
                elif row:
                    hits = self.catalog.get_product_evidence(row, question, retrieval_details=details)
                    data = [focused_card(row, product_card(row, hits), question,
                                         topics=arguments.get('evidence_topics', ()))]
            elif name == "verify_product_requirements":
                asin = product_id(arguments["reference"])
                row = self.catalog.get_products([asin]).get(asin)
                requirements = {key: value for key, value in arguments.items() if key != "reference"}
                data = [verify_product_requirements(row, **requirements)] if row else []
            elif name == 'get_order_details':
                data = self.orders.details(self.access, **arguments)
            elif name == "analyze_orders":
                data = self.orders.analyze(self.access, **arguments)
            elif name == "search_buying_knowledge":
                data = self.knowledge_search(**arguments)
                if self.knowledge_review is not None:
                    details['knowledge_review'] = self.knowledge_review
            elif name == 'get_price_history':
                if self.price_history is None:
                    return {'status': 'unavailable', 'hint': 'No price history source is configured.'}
                options = {key: value for key, value in arguments.items() if key != 'reference'}
                data = self.price_history.summary(self.access, product_id(arguments['reference']), **options)
                return {'status': 'ok' if data['offers'] else 'no_match', 'data': data,
                        'evidence_refs': data['evidence_refs']}
            elif name in {'list_store_arrivals', 'list_followed_store_arrivals'}:
                if name == 'list_followed_store_arrivals':
                    self.access.require_follow_reads()
                if self.store_arrivals is None:
                    return {'status': 'unavailable', 'hint': 'No synthetic store activity snapshot is configured.'}
                lookup = self.store_arrivals.list_store if name == 'list_store_arrivals' else self.store_arrivals.list_followed
                data = lookup(self.access, **arguments)
                listings = data['listings']
                for domain in {row['source_domain'] for row in listings}:
                    local = [row for row in listings if row['source_domain'] == domain]
                    products = self.catalog.get_products({row['product_id'] for row in local}, [domain])
                    for row in local:
                        row['title'] = products.get(row['product_id'], {}).get('title')
                return {'status': 'ok' if listings else 'no_match', 'data': data, 'evidence_refs': data['evidence_refs']}
            elif name in {"check_after_sales", "draft_after_sales", "submit_after_sales", 'get_after_sales_request', 'list_after_sales_requests'}:
                if self.after_sales is None:
                    return {"status": "unavailable", "hint": "No simulated after-sales backend configured"}
                operation = {"check_after_sales": "check", "draft_after_sales": "draft", "submit_after_sales": "submit",
                             'get_after_sales_request': 'lookup', 'list_after_sales_requests': 'list_requests'}[name]
                if name == 'submit_after_sales' and self.approved_draft is not None:
                    if (not self.approved_draft['submission_allowed']
                            or arguments['draft_id'] != self.approved_draft['request_id']):
                        return {'status': 'forbidden'}
                    arguments = arguments | {'expected_payload_sha256': self.approved_draft['payload_sha256']}
                data = getattr(self.after_sales, operation)(self.access, **arguments)
                if name in {'check_after_sales', 'draft_after_sales'} and data.get('reason') == 'price_protection_unavailable':
                    return {'status': 'unavailable', 'hint': 'No simulated price-protection policy and quote source are configured.'}
                if name == 'submit_after_sales':
                    if not isinstance(data, dict):
                        raise OSError('Malformed after-sales receipt')
                    state = data.get('state')
                    blocked = {
                        'confirmation_required': ('confirmation_required', 'Ask the user to review and confirm this draft in the trusted interface.'),
                        'recheck_required': ('recheck_required', 'Inspect the returned reason and the existing draft before any further action.'),
                        'not_found': ('no_match', 'No accessible draft matches this ID.'),
                    }.get(state) if isinstance(state, str) else None
                    if blocked is not None:
                        status, hint = blocked
                        return {'status': status, 'data': data, 'evidence_refs': [], 'hint': hint}
                    request_id = data.get('request_id')
                    if state != 'submitted' or not isinstance(request_id, str) or not request_id.strip():
                        raise OSError('Missing or inconsistent after-sales receipt')
                data = after_sales_tool_view(data)
            elif name == 'search_orders':
                data, details['pagination'] = self._orders(arguments)
            else:
                raise ValueError('Unsupported shopping tool')
        except PermissionError:
            return {"status": "forbidden"}
        except FieldVersionMismatch as error:
            return {'status': 'unavailable', 'retryable': False,
                    'current_source_sha256': error.actual_source_sha256,
                    'hint': 'The source field changed. Restart reading at start=0 with current_source_sha256 as expected_source_sha256; do not combine pages from different source_sha256 values.'}
        except EvidenceMismatch:
            return {'status': 'unavailable', 'hint': 'Indexed source spans do not match this catalog snapshot; rebuild or verify the index before answering.'}
        except OrderDataUnavailable as error:
            return {"status": "unavailable", "hint": str(error)}
        except ValueError:
            return {"status": "invalid_arguments"}
        except (OSError, sqlite3.Error) as error:
            if spec.effect == 'write':
                return {'status': 'write_outcome_unknown', 'retryable': False,
                        'data': {'state': 'unknown', 'draft_id': arguments.get('draft_id')}, 'evidence_refs': [],
                        'hint': 'The write may have completed. Do not submit a new request or claim success without checking backend state.'}
            return {"status": "unavailable", 'retryable': transient_error(error)}
        if name in {'search_orders', 'get_order_details', 'analyze_orders'}:
            details['reporting_context'] = order_report_context(
                self.access, start=arguments.get('start'), end=arguments.get('end'))
        if name == "search_orders":
            details['reporting_context']['date_basis'] = arguments.get('date_basis', 'ordered_at')
            refs = [line["evidence_ref"] for row in data for line in row["lines"]]
            refs.append(details['pagination']['evidence_ref'])
        elif name == 'get_order_details':
            refs = data.get('evidence_refs', []) if data else []
        elif name == "analyze_orders":
            refs = data.get("evidence_refs", [])
            if refs != ['orders:empty']:
                scope = [self.access.user_id, arguments, details['reporting_context'], data]
                identity = sha256(json.dumps(scope, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                details['analysis_evidence_ref'] = f'orders:analysis:{identity}'
        elif name == "search_buying_knowledge":
            refs = [row["evidence_ref"] for row in data]
        elif name in {"check_after_sales", "draft_after_sales", "submit_after_sales", 'get_after_sales_request', 'list_after_sales_requests'}:
            refs = data.get("evidence_refs", [])
            if data.get("request_id"):
                request_ref = f"after_sales:{data['request_id']}"
                if request_ref not in refs:
                    refs.append(request_ref)
        else:
            refs = [ref for card in data for ref in product_refs(card)]
        empty_analysis = name == "analyze_orders" and data.get("evidence_refs") == ["orders:empty"]
        missing_request = name in {'get_after_sales_request', 'check_after_sales'} and (data.get('state') == 'not_found' or data.get('reason') == 'not_found')
        partial_order_metadata = name == 'search_orders' and not data and not details['pagination']['match_count_complete']
        empty_order_page = name == 'search_orders' and details['pagination']['total_matches'] > 0
        if partial_order_metadata:
            details['hint'] = 'Some owned order items lack catalog metadata needed for the filters. An empty known-result page cannot establish that no matching purchase exists.'
        if name == 'draft_after_sales' and data.get('eligible') is False:
            status = 'no_match' if data.get('reason') == 'not_found' else 'ineligible'
        elif partial_order_metadata:
            status = 'unavailable'
        elif empty_analysis or missing_request:
            status = 'no_match'
        else:
            status = 'ok' if data or empty_order_page else 'no_match'
        return {"status": status, "data": data,
                "evidence_refs": list(dict.fromkeys(refs)), **details}

    def _orders(self, arguments):
        filters = {key: val for key, val in arguments.items()
                   if key not in {'category', 'item_query', 'product_reference', 'limit', 'offset'}}
        orders = self.orders.search_orders(self.access, **filters)
        limit = arguments.get("limit", 3)
        offset = arguments.get('offset', 0)
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError('Invalid order page offset or limit')
        category = arguments.get("category")
        query = arguments.get('item_query')
        query_terms = set(tokenize(query)) if query else set()
        if query is not None and not query_terms:
            raise ValueError('Item search requires English terms or a model number')
        singular_terms = {order_item_singular(term) for term in query_terms}
        reference = arguments.get('product_reference')
        exact_product = product_id(reference) if reference is not None else None
        filtered = bool(category or query_terms or exact_product)
        orders = [order for order in orders if order.get('lines')]
        total = len(orders)
        if not filtered:
            orders = orders[offset:offset + limit]
        lines = [line for order in orders for line in order['lines']
                 if exact_product is None or line['product_id'] == exact_product]
        ids = tuple(dict.fromkeys(line["product_id"] for line in lines))
        domains = tuple(dict.fromkeys(line['source_domain'] for line in lines if line.get('source_domain')))
        if any(not line.get('source_domain') for line in lines):
            domains = None
        products = self.catalog.get_products(ids, domains)
        result, unresolved, unresolved_lines = [], 0, 0
        for order in orders:
            matching, unknown = [], False
            for line in order["lines"]:
                asin = line["product_id"]
                if exact_product is not None and asin != exact_product:
                    continue
                product = products.get(asin) or {}
                categories = product.get('category_path') or []
                title = product.get('title') or ''
                if category and categories and not any(phrase_in(category, label) for label in categories):
                    continue
                missing_category = category and not categories
                item_terms = set(tokenize(' '.join([title, *categories]))) if query_terms else set()
                missing_terms = (not query_terms <= item_terms
                                 and not singular_terms <= {order_item_singular(term) for term in item_terms})
                if missing_terms and title and categories:
                    continue
                if missing_category or missing_terms:
                    unknown = True
                    unresolved_lines += 1
                    continue
                matching.append({
                    "line_no": line["line_no"], "product_id": asin, "title": product.get("title"),
                    "evidence_ref": f"order:{order['order_id']}:{line['line_no']}",
                })
            if matching:
                localized = local_order_dates(order, self.access)
                result.append({k: localized[k] for k in ("order_id", "ordered_at", "ordered_local_date",
                                                        "delivered_local_date", "status")} | {"lines": matching})
            elif unknown:
                unresolved += 1
        if filtered:
            total = len(result)
            result = result[offset:offset + limit]
        query = {key: value for key, value in arguments.items() if key not in {'offset', 'limit'}}
        reference = sha256(json.dumps([self.access.user_id, self.access.reference_at.isoformat(),
                                      str(self.access.timezone), query], sort_keys=True).encode()).hexdigest()[:24]
        has_more = offset + len(result) < total
        return result, {'offset': offset, 'limit': limit, 'returned': len(result),
                        'total_matches': total, 'has_more': has_more,
                        'next_offset': offset + len(result) if has_more else None,
                        'match_count_complete': unresolved == 0, 'unresolved_order_count': unresolved,
                        'line_matches_complete': unresolved_lines == 0, 'unresolved_line_count': unresolved_lines,
                        'item_query_scope': 'All terms, allowing regular plural forms, must match one item title or its catalog category labels.' if query_terms else None,
                        'count_unit': 'orders, not order lines or item quantities',
                        'evidence_ref': f'orders:query:{reference}',
                        'scope': 'Current authorized snapshot and filters; keep filters unchanged when paging.'}
