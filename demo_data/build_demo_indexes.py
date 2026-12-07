"""Build local SQLite indexes for demo_data/ and verify retrieval + eval_kit end-to-end (< 2s)."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from omnishop.agent.tools import AccessContext, Catalog, Orders
from omnishop.eval_kit.datasets import load_esci_jsonl
from omnishop.eval_kit.metrics import map_at_k, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from omnishop.retrieval.bm25 import iter_jsonl
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex, build as build_asin_index
from omnishop.retrieval.catalog_metadata_index import CatalogMetadataIndex, build as build_metadata_index
from omnishop.retrieval.order_index import OrderIndex, build as build_order_index
from omnishop.retrieval.source_catalog import search_source_catalog

DEMO = Path(__file__).resolve().parent
INDEX_DIR = DEMO / "indexes"


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    orders_path = DEMO / "orders.jsonl"
    order_db = INDEX_DIR / "orders.sqlite"
    if order_db.exists():
        order_db.unlink()
    build_order_index(orders_path, order_db)
    orders = Orders(orders_path, index=OrderIndex(order_db, _sha256(orders_path)))

    first_order = next(iter_jsonl(orders_path))
    ctx = AccessContext(first_order["user_id"], datetime(2026, 12, 1, tzinfo=timezone.utc), ZoneInfo("UTC"), True)
    detail = orders.details(ctx, first_order["order_id"])
    assert detail is not None and detail["order_id"] == first_order["order_id"]

    shards = sorted((DEMO / "products").glob("products_*.jsonl"))
    hashes = {p.stem.removeprefix("products_"): _sha256(p) for p in shards}
    meta_db = INDEX_DIR / "catalog_metadata.sqlite"
    asin_db = INDEX_DIR / "catalog_asin.sqlite"
    for db in (meta_db, asin_db):
        if db.exists():
            db.unlink()
    build_metadata_index(shards, meta_db)
    build_asin_index(shards, asin_db)

    catalog = Catalog(
        shards,
        {},
        asin_index=CatalogAsinIndex(asin_db, hashes),
        metadata_index=CatalogMetadataIndex(meta_db, hashes),
    )

    # Evaluate BM25 + eval_kit IR metrics across the 10-query demo ESCI set
    esci_queries = load_esci_jsonl(DEMO / "demo_retrieval_eval.jsonl")
    domain_products = {p.stem.removeprefix("products_"): list(iter_jsonl(p)) for p in shards}
    p5, r5, mrr5, ndcg5, map5 = [], [], [], [], []
    for q in esci_queries:
        hits = search_source_catalog(domain_products[q.domain], q.domain, {}, q.text, 5)
        ranking = [h["product_id"] for h in hits]
        p5.append(precision_at_k(ranking, q.graded_relevance, 5))
        r5.append(recall_at_k(ranking, q.graded_relevance, 5))
        mrr5.append(mrr_at_k(ranking, q.graded_relevance, 5))
        ndcg5.append(ndcg_at_k(ranking, q.graded_relevance, 5))
        map5.append(map_at_k(ranking, q.graded_relevance, 5))

    sample_cards = catalog.search_catalog(esci_queries[0].text, esci_queries[0].domain, limit=2)
    print(json.dumps({
        "demo_orders_indexed": sum(1 for _ in iter_jsonl(orders_path)),
        "demo_products_indexed": sum(len(v) for v in domain_products.values()),
        "sample_catalog_hits": [c["product_id"] for c in sample_cards],
        "demo_esci_bm25_metrics": {
            "precision_at_5": round(sum(p5) / len(p5), 4),
            "recall_at_5": round(sum(r5) / len(r5), 4),
            "mrr_at_5": round(sum(mrr5) / len(mrr5), 4),
            "ndcg_at_5": round(sum(ndcg5) / len(ndcg5), 4),
            "map_at_5": round(sum(map5) / len(map5), 4),
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
