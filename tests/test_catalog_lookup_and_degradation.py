from datetime import datetime, timezone
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.shopping_tools import ShoppingTools
from omnishop.agent.tools import AccessContext, Catalog
from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex, CatalogIndexMismatch, build
from omnishop.retrieval.qwen_query import EmbeddingQuotaExceeded
from omnishop.runtime.artifacts import digest


def product(asin, title, *, price=20, domain='Electronics'):
    return {'parent_asin': asin, 'source_domain': domain, 'title': title, 'price': price, 'currency': 'USD',
            'category_path': ['Tablet Cases'], 'features': ['Compatible with iPad Air 2'], 'description': [],
            'eligibility': {'retrieval_qa': True, 'budget_recommendation': True}}


def shard(tmp_path, domain, rows):
    path = tmp_path / f'products_{domain}.jsonl'
    path.write_text('\n\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n', encoding='utf-8')
    return path


def test_indexed_get_products_preserves_shard_order_and_refuses_wrong_source(tmp_path, monkeypatch):
    shared_a = product('B000000001', 'Hülle Air 2')
    tail = product('B000000002', 'Case with strap')
    shared_b = product('B000000001', 'Office title', domain='Office_Products')
    paths = [shard(tmp_path, 'Electronics', [shared_a, tail]), shard(tmp_path, 'Office_Products', [shared_b])]
    index_path = tmp_path / 'asin.sqlite'
    build(paths, index_path)
    hashes = {path.stem.removeprefix('products_'): digest(path) for path in paths}
    index = CatalogAsinIndex(index_path, hashes)
    catalog = Catalog(paths, {}, asin_index=index)
    monkeypatch.setattr('omnishop.agent.tools.iter_jsonl', lambda *_: pytest.fail('Unexpected JSONL scan'))
    expected = [shared_a, tail]
    found = catalog.get_products(['B000000002', 'B000000001', 'MISSING'])
    assert list(found.values()) == expected
    assert list(catalog.get_products(['B000000001'], ['Office_Products', 'Electronics']).values()) == [shared_b]
    assert catalog.get_products(['B000000001'], ['unknown']) == {}
    mutated = dict(hashes, Electronics='changed')
    with pytest.raises(CatalogIndexMismatch, match='different source shards'):
        CatalogAsinIndex(index_path, mutated)


def test_encoder_outage_keeps_hard_filters_and_does_not_retry_per_item(tmp_path):
    cheap = product('B000000001', 'Air 2 rugged case with removable strap')
    expensive = product('B000000002', 'Air 2 rugged case with removable strap', price=70)
    path = shard(tmp_path, 'Electronics', [expensive, cheap])
    attempts = []

    def encode(query):
        attempts.append(query)
        raise ConnectionError('fixture')

    def dense_search(*_, **__):
        pytest.fail('Unavailable dense query must not reach the index')

    catalog = Catalog([path], {}, query_encoder=SimpleNamespace(encode=encode),
        vector_index=SimpleNamespace(search_product_ids=dense_search, search_product_chunks=dense_search),
        bm25_index=SimpleNamespace(search_product_ids=lambda *_, **__: ['B000000002', 'B000000001']))
    access = AccessContext(None, datetime(2026, 11, 25, tzinfo=timezone.utc), ZoneInfo('UTC'))
    tools = ShoppingTools(catalog, None, access)
    result = tools.execute('search_catalog', {'query': 'rugged case with strap', 'domain': 'Electronics',
                           'budget_minor': 3000, 'compatible_with': 'iPad Air 2', 'limit': 1})
    assert result['status'] == 'ok' and [row['product_id'] for row in result['data']] == ['B000000001']
    assert result['retrieval'] == {'mode': 'lexical_only', 'reason': 'query_encoder_unavailable'}
    assert len(attempts) == 1
    evidence = tools.execute('get_product_evidence', {'reference': 'B000000001', 'question': 'What about the strap?'})
    assert evidence['status'] == 'ok' and evidence['retrieval'] == result['retrieval']
    assert any('strap' in hit['quote'] for hit in evidence['data'][0]['evidence'])

    def denied(_query):
        raise EmbeddingQuotaExceeded('fixture quota')

    catalog.query_encoder = SimpleNamespace(encode=denied)
    result = tools.execute('search_catalog', {'query': 'case', 'domain': 'Electronics'})
    assert result['status'] == 'unavailable' and 'retrieval' not in result
