from datetime import datetime
import json
from zoneinfo import ZoneInfo

from omnishop.agent.tools import AccessContext, Orders


def test_cash_flow_old_order_refund_partial_month_and_future_refund(tmp_path):
    rows = [{
        'order_id': 'OLD', 'user_id': 'owner', 'status': 'delivered',
        'ordered_at': '2026-08-01T12:00:00+00:00', 'delivered_at': '2026-08-03T12:00:00+00:00',
        'lines': [{'product_id': 'P1', 'quantity': 5, 'paid_amount_minor': 10000,
                   'refund_amount_minor': 8000, 'refunded_at': '2026-10-16T12:00:00+00:00'}],
    }, {
        'order_id': 'NEW', 'user_id': 'owner', 'status': 'delivered',
        'ordered_at': '2026-10-10T12:00:00+00:00', 'delivered_at': '2026-10-11T12:00:00+00:00',
        'lines': [{'product_id': 'P2', 'quantity': 1, 'paid_amount_minor': 5000,
                   'refund_amount_minor': 4000, 'refunded_at': '2026-12-01T12:00:00+00:00'}],
    }]
    path = tmp_path / 'orders.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    orders = Orders(path)
    access = AccessContext('owner', datetime.fromisoformat('2026-11-01T12:00:00+00:00'), ZoneInfo('America/New_York'), True)
    cash = orders.analyze(access, analysis='cash_flow_by_month', start='2026-10-15', end='2026-10-20')
    assert cash['rows']['2026-10'] == {'paid_minor': 0, 'refund_minor': 8000, 'net_minor': -8000}
    ranked = orders.analyze(access, analysis='order_extrema', criterion='highest_net')
    assert ranked['order']['order_id'] == 'NEW'
    summary = orders.analyze(access, analysis='purchase_summary')
    assert dict(summary['repeat_products']) == {'P1': 1, 'P2': 1}
    months = orders.analyze(access, analysis='spend_by_month', start='2026-08-01', end='2026-11-01')
    assert months['rows']['2026-09'] == {'paid_minor': 0, 'refund_minor': 0, 'net_minor': 0}


def test_order_analysis_reports_missing_data_and_validates_criterion(tmp_path):
    import pytest
    from omnishop.agent.tools import OrderDataUnavailable
    path = tmp_path / 'orders.jsonl'
    access = AccessContext('owner', datetime.fromisoformat('2026-11-01T12:00:00+00:00'), ZoneInfo('UTC'), True)
    order = {'order_id': 'A', 'user_id': 'owner', 'ordered_at': '2026-10-01T12:00:00+00:00',
             'status': 'delivered', 'lines': [{'product_id': 'P'}]}
    path.write_text(json.dumps(order) + '\n')
    with pytest.raises(OrderDataUnavailable):
        Orders(path).analyze(access, analysis='average_order')
    with pytest.raises(ValueError):
        Orders(path).analyze(access, analysis='order_extrema')
    order['lines'] = [{'product_id': 'P', 'paid_amount_minor': 100, 'refund_amount_minor': 50}]
    path.write_text(json.dumps(order) + '\n')
    with pytest.raises(OrderDataUnavailable):
        Orders(path).analyze(access, analysis='spend_by_month')
    order['currency'] = 'EUR'
    path.write_text(json.dumps(order) + '\n')
    with pytest.raises(OrderDataUnavailable):
        Orders(path).analyze(access, analysis='average_order')
    path.write_text('')
    result = Orders(path).analyze(access, analysis='spend_by_month', start='2026-10-01', end='2026-11-01')
    assert result['rows'] == {'2026-10': {'paid_minor': 0, 'refund_minor': 0, 'net_minor': 0}}
