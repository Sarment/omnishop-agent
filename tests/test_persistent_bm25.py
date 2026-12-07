import json

from omnishop.retrieval.persistent_bm25 import PersistentBM25, build


def test_persistent_bm25_roundtrip(tmp_path):
    root = tmp_path / "vectors"
    shard = root / "Electronics"
    shard.mkdir(parents=True)
    import numpy as np

    rows = [
        {"parent_asin": "P1", "document_id": "P1:0", "text": "wireless neckband headphones", "source_domain": "Electronics"},
        {"parent_asin": "P1", "document_id": "P1:1", "text": "neckband headphones wireless", "source_domain": "Electronics"},
        {"parent_asin": "P2", "document_id": "P2:0", "text": "replacement ear pads for headphones", "source_domain": "Electronics"},
    ]
    metadata = "".join(json.dumps(row) + "\n" for row in rows).encode()
    with (shard / "00000.npz").open("wb") as handle:
        np.savez_compressed(handle, vectors=np.zeros((3, 2), dtype=np.float32),
                            chunks_jsonl=np.frombuffer(metadata, dtype=np.uint8))
    build(root, tmp_path / "bm25", dimensions=2, model_sha256="x")
    index = PersistentBM25(tmp_path / "bm25" / "manifest.json")
    assert index.search("neckband headphones", domain="Electronics", limit=1)[0][0]["parent_asin"] == "P1"
    assert index.search_product_ids("neckband headphones", domain="Electronics", limit=2) == ["P1", "P2"]
    assert index.search_product_ids("neckband headphones", domain="Electronics", limit=1,
                                    allowed_product_ids={"P2"}) == ["P2"]
    assert index.search_product_ids("headphones", domain="Electronics", allowed_product_ids=set()) == []
