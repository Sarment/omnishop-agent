from hashlib import sha256
import json

import pytest

from omnishop.agent.tools import Catalog
from omnishop.retrieval.catalog_metadata_index import CatalogMetadataIndex, build as build_metadata_index


def _product(asin, price, category, *, retrieval_qa=True, budget_rec=True, scope="primary_catalog"):
    return {
        "parent_asin": asin,
        "source_domain": "Electronics",
        "catalog_scope": scope,
        "title": f"Protective tablet case {asin}",
        "category_path": ["Electronics", category],
        "price": price,
        "currency": "USD" if price is not None else None,
        "store": None,
        "features": ["Fits iPad Air 2."],
        "description": [],
        "attributes": [],
        "eligibility": {"retrieval_qa": retrieval_qa, "budget_recommendation": budget_rec},
    }


def test_metadata_index_prefilters_and_pushes_allowed_ids_to_indexes(tmp_path):
    rows = [
        _product("B000000001", 19.0, "Cases"),
        _product("B000000002", 25.0, "Cases"),
        _product("B000000003", None, "Cases", budget_rec=False),
        _product("B000000004", 15.0, "Cables"),
        _product("B000000005", 10.0, "Cases", scope="excluded_scope"),
        _product("B000000006", 10.0, "Cases"),
    ]
    shard = tmp_path / "products_Electronics.jsonl"
    shard.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    db_path = tmp_path / "meta.sqlite"
    build_metadata_index([shard], db_path)
    shard_hash = sha256(shard.read_bytes()).hexdigest()
    meta = CatalogMetadataIndex(db_path, {"Electronics": shard_hash})

    seen_allowed = {}

    class RecordingBM25:
        def search_product_ids(self, query, *, domain, limit=50, allowed_product_ids=None):
            seen_allowed["bm25"] = allowed_product_ids
            return [asin for asin in ["B000000002", "B000000001"] if allowed_product_ids is None or asin in allowed_product_ids]

    class RecordingVector:
        def search_product_ids(self, query_vector, *, limit=50, source_domain=None, allowed_product_ids=None):
            seen_allowed["dense"] = allowed_product_ids
            return [asin for asin in ["B000000001"] if allowed_product_ids is None or asin in allowed_product_ids]

    class StubEncoder:
        def encode(self, query):
            return [1.0]

    exclusions = {"B000000006": "Electronics"}
    catalog = Catalog(
        [shard],
        exclusions,
        bm25_index=RecordingBM25(),
        vector_index=RecordingVector(),
        query_encoder=StubEncoder(),
        metadata_index=meta,
    )
    cards = catalog.search_catalog(
        "tablet case",
        "Electronics",
        category_path=["Cases"],
        budget_minor=2000,
        budget_inclusive=False,
    )
    assert [card["product_id"] for card in cards] == ["B000000001"]
    assert seen_allowed["bm25"] == {"B000000001"}
    assert seen_allowed["dense"] == {"B000000001"}

    # Empty prefilter result short-circuits without calling BM25 or vector indexes.
    seen_allowed.clear()
    details = {}
    empty = catalog.search_catalog("tablet case", "Electronics", budget_minor=500, retrieval_details=details)
    assert empty == []
    assert details["no_eligible_product_in_domain"] is True
    assert seen_allowed == {}


def test_bounded_widening_reuses_indexes_instead_of_full_file_scan(tmp_path, monkeypatch):
    rows = [_product("B000000001", 19.0, "Cases"), _product("B000000002", 18.0, "Cases")]
    rows[0]["features"] = ["Fits iPad Air 5."]
    rows[1]["features"] = ["Fits iPad Air 2."]
    shard = tmp_path / "products_Electronics.jsonl"
    shard.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    observed_limits = []

    class WideningBM25:
        def search_product_ids(self, query, *, domain, limit=50, allowed_product_ids=None):
            observed_limits.append(limit)
            return ["B000000001", "B000000002"] if limit >= 250 else ["B000000001"]

    catalog = Catalog([shard], {}, bm25_index=WideningBM25())
    import omnishop.agent.tools as tools_mod

    monkeypatch.setattr(tools_mod, "search_source_catalog", lambda *args, **kwargs: pytest.fail("unindexed fallback scan ran"))
    cards = catalog.search_catalog("tablet case", "Electronics", compatible_with="iPad Air 2", limit=1)
    assert [card["product_id"] for card in cards] == ["B000000002"]
    assert observed_limits == [50, 250]
