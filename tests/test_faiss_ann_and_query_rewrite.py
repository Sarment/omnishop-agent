import numpy as np
import pytest

from omnishop.retrieval.bm25 import BM25Index
from omnishop.retrieval.faiss_ann import FaissANNIndex
from omnishop.retrieval.query_rewrite import DeterministicQueryNormalizer, multi_query_rrf_search


def test_faiss_ann_flat_hnsw_ivfpq_and_save_load(tmp_path):
    rng = np.random.default_rng(7)
    n, dim = 600, 64
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    parents = [f"ASIN-{i % 300}" for i in range(n)]  # deliberate 2 chunks per parent to test dedup

    flat = FaissANNIndex.build(vectors, parents, index_type="flat_ip")
    hnsw = FaissANNIndex.build(vectors, parents, index_type="hnsw", hnsw_m=16, ef_construction=64, ef_search=32)
    ivfpq = FaissANNIndex.build(vectors, parents, index_type="ivf_pq", nlist=16, pq_m=16, pq_bits=8, nprobe=8)

    # Compressed IVF-PQ must be materially smaller than Flat-IP
    assert ivfpq.memory_bytes < flat.memory_bytes

    q = vectors[42] + 0.01 * rng.normal(size=dim).astype(np.float32)
    gt = set(flat.search_product_ids(q, limit=10))
    got_hnsw = hnsw.search_product_ids(q, limit=10)
    got_ivf = ivfpq.search_product_ids(q, limit=10)

    assert len(got_hnsw) == 10 and len(set(got_hnsw)) == 10
    assert len(gt.intersection(got_hnsw)) >= 8
    assert len(gt.intersection(got_ivf)) >= 5

    save_dir = tmp_path / "ann"
    hnsw.save(save_dir)
    loaded = FaissANNIndex.load(save_dir)
    assert loaded.search_product_ids(q, limit=10) == got_hnsw


def test_query_normalizer_and_exclusion_demotion():
    norm = DeterministicQueryNormalizer()
    rw = norm.rewrite("48mm lense cap without cord")
    assert "without cord" not in rw.positive_query.lower()
    assert "cord" in rw.excluded_terms
    assert "48 mm" in rw.positive_query.lower()
    assert "lens" in rw.positive_query.lower()

    docs = [
        {"id": "P_WITH_BLOCK", "text": "Chef Knife Set with Wooden Storage Block Dishwasher Safe"},
        {"id": "P_NO_BLOCK", "text": "Chef Knife Set 6-Piece Stainless Steel Without Block Dishwasher Safe"},
        {"id": "P_OTHER", "text": "Cutting Board Plastic Large"},
    ]
    texts = {d["id"]: d["text"] for d in docs}
    bm25 = BM25Index(docs)

    ranked, _ = multi_query_rrf_search(
        "dishwasher safe knife set without block",
        lambda q, lim: [d["id"] for d, _ in bm25.search(q, limit=lim)],
        doc_text_fn=texts.get,
        rewriter=norm,
        limit=10,
    )
    assert ranked[0] == "P_NO_BLOCK"
