from dataclasses import replace
from datetime import datetime
import json
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.tools import AccessContext, OrderDataUnavailable, Orders, local_order_dates, order_report_context


@pytest.fixture
def history(tmp_path):
    rows = [
        {'order_id': 'OWN', 'user_id': 'owner', 'ordered_at': '2026-10-01T12:00:00+00:00',
         'delivered_at': '2026-10-04T12:00:00+00:00', 'status': 'delivered', 'currency': 'USD',
         'lines': [{'line_no': 1, 'product_id': 'P1', 'quantity': 2, 'paid_amount_minor': 6000,
                    'refund_amount_minor': 2500, 'refunded_at': '2026-10-10T12:00:00+00:00'},
                   {'line_no': 2, 'product_id': 'P2', 'quantity': 1, 'paid_amount_minor': 1997,
                    'refund_amount_minor': 0}]},
        {'order_id': 'PRIVATE', 'user_id': 'other', 'ordered_at': '2026-10-01T12:00:00+00:00',
         'status': 'delivered', 'lines': []},
    ]
    path = tmp_path / 'orders.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    context = AccessContext('owner', datetime.fromisoformat('2026-10-06T12:00:00+00:00'), ZoneInfo('UTC'), True)
    return Orders(path), context, rows


def test_line_totals_and_future_refund_are_not_confused_with_catalog_price(history):
    orders, context, _ = history
    result = orders.details(context, 'OWN')
    assert result['lines'][0]['paid_amount_minor'] == 6000
    assert result['lines'][0]['quantity'] == 2
    assert result['lines'][0]['refund_amount_minor'] == 0
    assert result['lines'][0]['net_amount_minor'] == 6000
    assert result['lines'][0]['refunded_at'] is None
    assert result['lines'][1]['paid_amount_minor'] == 1997
    assert result['amount_basis'] == 'order_line_total_minor_not_unit_price'
    later = replace(context, reference_at=datetime.fromisoformat('2026-10-11T12:00:00+00:00'))
    assert orders.details(later, 'OWN')['lines'][0]['net_amount_minor'] == 3500


def test_details_require_owned_order_and_authenticated_grant(history):
    orders, context, _ = history
    assert orders.details(context, 'PRIVATE') is None
    assert orders.details(context, 'MISSING') is None
    with pytest.raises(PermissionError):
        orders.details(replace(context, allow_order_reads=False), 'OWN')
    with pytest.raises(PermissionError):
        orders.details(replace(context, user_id=None), 'OWN')


def test_missing_payment_stays_unknown_and_missing_refund_time_fails(history):
    orders, context, rows = history
    del rows[0]['lines'][0]['paid_amount_minor']
    rows[0]['lines'][0]['refund_amount_minor'] = 0
    orders.path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    result = orders.details(context, 'OWN')
    assert result['lines'][0]['paid_amount_minor'] is None
    assert result['lines'][0]['net_amount_minor'] is None
    rows[0]['lines'][0].update(paid_amount_minor=6000, refund_amount_minor=2500)
    del rows[0]['lines'][0]['refunded_at']
    orders.path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(OrderDataUnavailable, match='timestamp'):
        orders.details(context, 'OWN')


@pytest.mark.parametrize('timestamp,zone,expected', [
    ('2026-07-01T02:00:00+00:00', 'America/New_York', '2026-06-30'),
    ('2026-07-01T02:00:00+00:00', 'UTC', '2026-07-01'),
    ('2025-12-31T20:00:00+00:00', 'Asia/Shanghai', '2026-01-01'),
])
def test_local_dates_cross_month_and_year_without_changing_source(timestamp, zone, expected):
    context = AccessContext('owner', datetime.fromisoformat('2026-11-06T17:00:00+00:00'), ZoneInfo(zone), True)
    source = {'ordered_at': timestamp, 'delivered_at': '2026-12-01T00:00:00+00:00'}
    result = local_order_dates(source, context)
    assert result['ordered_local_date'] == expected
    assert result['delivered_local_date'] is None
    assert result['ordered_at'] == timestamp
    assert 'ordered_local_date' not in source


def test_report_scope_exposes_snapshot_cutoff_without_claiming_full_month(history):
    _, context, _ = history
    actual = order_report_context(context, start='2026-09-01', end='2026-11-01')
    assert actual['snapshot_month'] == '2026-10'
    assert actual['requested_end_after_snapshot'] is True
    assert actual['snapshot_local'] == '2026-10-06T12:00:00+00:00'
    assert 'month-to-date' in actual['scope_notice']
    assert order_report_context(context, end='2026-10-01')['requested_end_after_snapshot'] is False
