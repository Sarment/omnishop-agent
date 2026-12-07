from datetime import datetime, timezone
from hashlib import sha256
import json
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.after_sales import AfterSales
from omnishop.agent.tools import AccessContext, Orders
from omnishop.retrieval.order_index import OrderIndex, OrderIndexMismatch, build as build_order_index


def _sample_orders():
    return [
        {
            "order_id": "ORD-U1-1",
            "user_id": "u1",
            "ordered_at": "2026-10-01T12:00:00+00:00",
            "delivered_at": "2026-10-05T12:00:00+00:00",
            "status": "delivered",
            "currency": "USD",
            "paid_amount_minor": 2000,
            "lines": [{
                "line_no": 1, "product_id": "B000000001", "source_domain": "Electronics",
                "quantity": 1, "paid_amount_minor": 2000, "refund_amount_minor": 0,
                "after_sales_status": "none", "replacement_in_stock": True,
            }],
        },
        {
            "order_id": "ORD-U1-2",
            "user_id": "u1",
            "ordered_at": "2026-10-10T12:00:00+00:00",
            "delivered_at": None,
            "status": "shipped",
            "currency": "USD",
            "paid_amount_minor": 1500,
            "lines": [{
                "line_no": 1, "product_id": "B000000002", "source_domain": "Electronics",
                "quantity": 1, "paid_amount_minor": 1500, "refund_amount_minor": 0,
                "after_sales_status": "none", "replacement_in_stock": False,
            }],
        },
        {
            "order_id": "ORD-U2-1",
            "user_id": "u2",
            "ordered_at": "2026-10-03T12:00:00+00:00",
            "delivered_at": "2026-10-06T12:00:00+00:00",
            "status": "delivered",
            "currency": "USD",
            "paid_amount_minor": 9900,
            "lines": [{
                "line_no": 1, "product_id": "B000000003", "source_domain": "Electronics",
                "quantity": 1, "paid_amount_minor": 9900, "refund_amount_minor": 0,
                "after_sales_status": "none", "replacement_in_stock": True,
            }],
        },
    ]


def test_order_index_matches_unindexed_queries_and_enforces_owner(tmp_path):
    orders_path = tmp_path / "orders.jsonl"
    orders_path.write_text("".join(json.dumps(row) + "\n" for row in _sample_orders()), encoding="utf-8")
    db_path = tmp_path / "orders.sqlite"
    build_order_index(orders_path, db_path)
    digest = sha256(orders_path.read_bytes()).hexdigest()
    index = OrderIndex(db_path, digest)

    indexed = Orders(orders_path, index=index)
    lazy = Orders(orders_path)
    ctx_u1 = AccessContext("u1", datetime(2026, 10, 20, tzinfo=timezone.utc), ZoneInfo("UTC"), True)
    ctx_u2 = AccessContext("u2", datetime(2026, 10, 20, tzinfo=timezone.utc), ZoneInfo("UTC"), True)

    assert indexed.details(ctx_u1, "ORD-U1-1") == lazy.details(ctx_u1, "ORD-U1-1")
    assert indexed.details(ctx_u1, "ORD-U2-1") is None
    assert lazy.details(ctx_u1, "ORD-U2-1") is None
    assert indexed.search_orders(ctx_u1) == lazy.search_orders(ctx_u1)
    assert indexed.search_orders(ctx_u1, statuses=("delivered",)) == lazy.search_orders(ctx_u1, statuses=("delivered",))
    assert indexed.search_orders(ctx_u1, date_basis="delivered_at") == lazy.search_orders(ctx_u1, date_basis="delivered_at")
    assert indexed.search_orders(ctx_u2, oldest_first=True) == lazy.search_orders(ctx_u2, oldest_first=True)

    with pytest.raises(OrderIndexMismatch):
        OrderIndex(db_path, "0" * 64)


def test_lazy_order_index_refreshes_when_file_changes_and_after_sales_uses_get_order(tmp_path, monkeypatch):
    orders_path = tmp_path / "orders.jsonl"
    rows = _sample_orders()
    orders_path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    orders = Orders(orders_path)
    ctx_u1 = AccessContext("u1", datetime(2026, 10, 20, tzinfo=timezone.utc), ZoneInfo("UTC"), True)
    assert [row["order_id"] for row in orders.search_orders(ctx_u1)] == ["ORD-U1-1"]

    # Overwrite with a different size/content so the lazy offset cache invalidates cleanly.
    orders_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert [row["order_id"] for row in orders.search_orders(ctx_u1)] == ["ORD-U1-2", "ORD-U1-1"]

    policy = {"version": "v3", "return_window_days": 30, "exchange_window_days": 30, "excluded_domains": []}
    sales = AfterSales(orders, policy, tmp_path / "sales.sqlite")
    monkeypatch.setattr(orders, "search_orders", lambda *args, **kwargs: pytest.fail("full search_orders called"))
    checked = sales.check(ctx_u1, "ORD-U1-1", 1, "return")
    assert checked["eligible"] is True
