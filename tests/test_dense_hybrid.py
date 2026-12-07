import unittest

import numpy as np

from omnishop.retrieval.bm25 import BM25Index
from omnishop.retrieval.dense import DenseIndex, normalize_rows
from omnishop.retrieval.hybrid import HybridRRFIndex


class FakeEmbeddingModel:
    def query_embed(self, texts):
        mapping = {
            "quiet cleaner": np.array([1.0, 0.0], dtype=np.float32),
        }
        return iter(mapping[text] for text in texts)


class DenseHybridTest(unittest.TestCase):
    def test_normalize_rows_handles_zero_vector(self) -> None:
        result = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
        self.assertAlmostEqual(float(np.linalg.norm(result[0])), 1.0)
        self.assertEqual(float(np.linalg.norm(result[1])), 0.0)

    def test_dense_and_hybrid_rankings(self) -> None:
        documents = [
            {"document_id": "d1", "parent_asin": "P1", "text": "low noise compact vacuum"},
            {"document_id": "d2", "parent_asin": "P2", "text": "wireless headphones"},
        ]
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        dense = DenseIndex(documents, embeddings, FakeEmbeddingModel())
        self.assertEqual(dense.search("quiet cleaner", 1)[0][0]["parent_asin"], "P1")

        hybrid = HybridRRFIndex(BM25Index(documents), dense, candidate_k=2)
        self.assertEqual(hybrid.search("quiet cleaner", 1)[0][0]["parent_asin"], "P1")


if __name__ == "__main__":
    unittest.main()

