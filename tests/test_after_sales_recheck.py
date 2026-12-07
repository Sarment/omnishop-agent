from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.tools import AccessContext, Orders


@pytest.fixture
def sale(tmp_path):
    order = {'order_id': 'OWN', 'user_id': 'owner', 'ordered_at': '2026-10-01T00:00:00+00:00',
             'delivered_at': '2026-10-10T00:00:00+00:00', 'status': 'delivered', 'currency': 'USD',
             'lines': [{'line_no': 1, 'product_id': 'P', 'source_domain': 'Home_and_Kitchen',
                        'quantity': 2, 'paid_amount_minor': 2000, 'refund_amount_minor': 0,
                        'after_sales_status': 'none', 'replacement_in_stock': True}]}
    path = tmp_path / 'orders.jsonl'
    path.write_text(json.dumps(order) + '\n')
    policy = {'version': 'mock-test-v1', 'return_window_days': 30, 'exchange_window_days': 15,
              'excluded_domains': []}
    access = AccessContext('owner', datetime(2026, 10, 15, tzinfo=timezone.utc), ZoneInfo('UTC'), True)
    service = AfterSales(Orders(path), policy, tmp_path / 'requests.sqlite', clock=lambda: datetime(2030, 1, 1, tzinfo=timezone.utc))
    return service, access, order


@pytest.mark.parametrize('field,value', [('quantity', 0), ('quantity', True),
    ('paid_amount_minor', '2000'), ('paid_amount_minor', -1), ('refund_amount_minor', None),
    ('refund_amount_minor', False), ('refund_amount_minor', 2001), ('product_id', ''),
    ('source_domain', None), ('after_sales_status', None), ('replacement_in_stock', 'false')])
def test_malformed_order_data_cannot_authorize_exchange_or_create_draft(sale, field, value):
    service, access, order = sale
    order['lines'][0][field] = value
    service.orders.path.write_text(json.dumps(order) + '\n')
    result = service.draft(access, 'OWN', 1, 'exchange', 'Wrong size.')
    assert result == {'reason': 'insufficient_data', 'eligible': False}
    with sqlite3.connect(service.database) as db:
        assert db.execute('SELECT count(*) FROM requests').fetchone()[0] == 0


def test_unknown_refund_cannot_be_treated_as_zero_but_returns_do_not_need_inventory(sale):
    service, access, order = sale
    line = order['lines'][0]
    line.pop('replacement_in_stock')
    service.orders.path.write_text(json.dumps(order) + '\n')
    assert service.check(access, 'OWN', 1, 'return')['eligible'] is True
    assert service.check(access, 'OWN', 1, 'exchange')['reason'] == 'insufficient_data'
    line.pop('refund_amount_minor')
    service.orders.path.write_text(json.dumps(order) + '\n')
    assert service.check(access, 'OWN', 1, 'return')['reason'] == 'insufficient_data'


@pytest.mark.parametrize('mutation,expected', [
    ('quantity', 'draft_changed'), ('payment', 'draft_changed'), ('product', 'draft_changed'),
    ('refund', 'existing_after_sales'), ('refund_missing_timestamp', 'insufficient_data'),
    ('state', 'existing_after_sales'),
    ('delivery', 'not_delivered'), ('stock', 'replacement_unavailable'),
    ('policy', 'draft_changed'), ('corrupt_stock', 'insufficient_data'),
])
def test_confirmed_whole_line_draft_cannot_submit_after_material_change(sale, mutation, expected):
    service, access, order = sale
    draft = service.draft(access, 'OWN', 1, 'exchange', 'Wrong size.')
    key = draft['draft_id']
    digest = service.lookup(access, key)['payload_sha256']
    assert service.confirm(access, key, expected_payload_sha256=digest)
    line = order['lines'][0]
    if mutation == 'quantity': line['quantity'] = 1
    if mutation == 'payment': line['paid_amount_minor'] = 1500
    if mutation == 'product': line['product_id'] = 'OTHER'
    if mutation == 'refund':
        line.update(refund_amount_minor=100, refunded_at=access.reference_at.isoformat())
    if mutation == 'refund_missing_timestamp':
        line['refund_amount_minor'] = 100
    if mutation == 'state': line['after_sales_status'] = 'pending'
    if mutation == 'delivery': order['status'] = 'shipped'
    if mutation == 'stock': line['replacement_in_stock'] = False
    if mutation == 'policy': service.policy['version'] = 'mock-test-v2'
    if mutation == 'corrupt_stock': line['replacement_in_stock'] = 'false'
    service.orders.path.write_text(json.dumps(order) + '\n')
    assert service.submit(access, key)['reason'] == expected
    assert service.lookup(access, key)['state'] == 'confirmed'
    with sqlite3.connect(service.database) as db:
        assert db.execute("SELECT count(*) FROM requests WHERE status='submitted'").fetchone()[0] == 0


def test_duplicate_line_identifiers_do_not_select_one_arbitrary_product(sale):
    service, access, order = sale
    order['lines'].append(deepcopy(order['lines'][0]) | {'product_id': 'OTHER'})
    service.orders.path.write_text(json.dumps(order) + '\n')
    assert service.check(access, 'OWN', 1, 'return')['reason'] == 'insufficient_data'


@pytest.mark.parametrize('line_no', [True, 0, -1, '1'])
def test_direct_backend_does_not_coerce_line_identifiers(sale, line_no):
    service, access, _ = sale
    with pytest.raises(ValueError):
        service.check(access, 'OWN', line_no, 'return')
