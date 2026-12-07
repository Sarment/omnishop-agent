"""Exact cosine search over contiguous vectors with lazy source metadata."""

from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from omnishop.retrieval.catalog_vector_index import normalize_query

BLOCK_ROWS = 8192


def build(vector_manifest: Path, output: Path, *, reuse_vectors=False):
    source = json.loads(vector_manifest.read_text())
    root = Path(source["root"])
    output.mkdir(parents=True, exist_ok=True)
    shape = (source["rows"], source["dimensions"])
    vectors_path = output / "vectors.f32.mmap"
    vectors = np.memmap(vectors_path, mode="r" if reuse_vectors else "w+", dtype=np.float32, shape=shape)
    if vectors_path.stat().st_size != shape[0] * shape[1] * 4:
        raise ValueError("Unexpected mmap vector size")
    shards = []
    parents = []
    offset = 0
    for shard in source["shards"]:
        with np.load(root / shard["path"], allow_pickle=False) as payload:
            matrix = payload["vectors"]
            lines = payload["chunks_jsonl"].tobytes().splitlines()
            end = offset + len(matrix)
            if len(matrix) != len(lines) or len(matrix) != shard["rows"]:
                raise ValueError(f"Inconsistent row count: {shard['path']}")
            if reuse_vectors:
                if not np.array_equal(vectors[offset:end], matrix):
                    raise ValueError(f"Vector data differs: {shard['path']}")
            else:
                vectors[offset:end] = matrix
            parents.extend(json.loads(raw)["parent_asin"] for raw in lines)
        shards.append({"path": shard["path"], "start": offset, "end": end})
        offset = end
    if offset != shape[0]:
        raise ValueError("Inconsistent vector manifest row count")
    if not reuse_vectors:
        vectors.flush()
    np.save(output / "parents.npy", np.asarray(parents), allow_pickle=False)
    result = {
        "version": 2, "rows": shape[0], "dimensions": shape[1], "root": str(root.resolve()),
        "vectors": vectors_path.name, "parents": "parents.npy", "shards": shards,
        "model": source["model"], "model_sha256": source["model_sha256"],
    }
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output / "manifest.json")
    return result


class MMapVectorIndex:
    def __init__(self, manifest: Path, *, root: Path | None = None):
        self.manifest = json.loads(manifest.read_text())
        self.dimensions = self.manifest["dimensions"]
        self.root = root if root is not None else Path(self.manifest["root"])
        self.vectors = np.memmap(manifest.parent / self.manifest["vectors"], mode="r",
                                 dtype=np.float32, shape=(self.manifest["rows"], self.dimensions))
        self.parents = np.load(manifest.parent / self.manifest["parents"], mmap_mode="r", allow_pickle=False)
        if self.parents.shape != (len(self.vectors),):
            raise ValueError("Parent mapping and vector row counts differ")
        self.shards = self.manifest["shards"]
        self.starts = [row["start"] for row in self.shards]
        self.ranges = defaultdict(list)
        for shard in self.shards:
            ranges = self.ranges[Path(shard["path"]).parent.name]
            if ranges and ranges[-1][1] == shard["start"]:
                ranges[-1] = (ranges[-1][0], shard["end"])
            else:
                ranges.append((shard["start"], shard["end"]))

    def domain_ranges(self, domain):
        return self.ranges.get(domain, ()) if domain else [(0, len(self.vectors))]

    def search_rows(self, query_vector, *, limit=50, source_domain=None, products=True, allowed_product_ids=None):
        if limit < 1:
            raise ValueError("limit must be positive")
        query = normalize_query(query_vector, self.dimensions)
        best = {}
        for start, stop in self.domain_ranges(source_domain):
            for begin in range(start, stop, BLOCK_ROWS):
                end = min(begin + BLOCK_ROWS, stop)
                positions = None
                if allowed_product_ids is None:
                    scores = self.vectors[begin:end] @ query
                else:
                    positions = np.flatnonzero(np.fromiter(
                        (asin in allowed_product_ids for asin in self.parents[begin:end]), dtype=bool, count=end - begin,
                    )) + begin
                    if not positions.size:
                        continue
                    scores = self.vectors[positions] @ query
                order = np.argsort(-scores, kind="stable")
                block_seen = set()
                for local in order:
                    index = begin + int(local) if positions is None else int(positions[local])
                    key = str(self.parents[index]) if products else index
                    if key in block_seen:
                        continue
                    block_seen.add(key)
                    candidate = (float(scores[local]), index)
                    if key not in best or (-candidate[0], index) < (-best[key][0], best[key][1]):
                        best[key] = candidate
                    if len(block_seen) == limit:
                        break
        return [(index, score) for score, index in
                sorted(best.values(), key=lambda item: (-item[0], item[1]))[:limit]]

    def search_product_ids(self, query_vector, *, limit=50, source_domain=None, allowed_product_ids=None):
        return [str(self.parents[index]) for index, _ in
                self.search_rows(query_vector, limit=limit, source_domain=source_domain,
                                 allowed_product_ids=allowed_product_ids)]

    def search_product_chunks(self, query_vector, product_id, *, limit=3, source_domain=None):
        """Rank chunks inside one known product, without a global top-k cutoff."""
        if limit < 1:
            raise ValueError('limit must be positive')
        query = normalize_query(query_vector, self.dimensions)
        hits = []
        for start, stop in self.domain_ranges(source_domain):
            positions = np.flatnonzero(self.parents[start:stop] == product_id) + start
            if positions.size:
                scores = self.vectors[positions] @ query
                hits.extend((int(position), float(score)) for position, score in zip(positions, scores, strict=True))
        hits.sort(key=lambda item: (-item[1], item[0]))
        return self._materialize(hits[:limit])

    def _materialize(self, hits):
        metadata = {}
        results = []
        for index, score in hits:
            shard_id = bisect_right(self.starts, index) - 1
            shard = self.shards[shard_id]
            if shard_id not in metadata:
                with np.load(self.root / shard["path"], allow_pickle=False) as payload:
                    metadata[shard_id] = payload["chunks_jsonl"].tobytes().splitlines()
            results.append((json.loads(metadata[shard_id][index - shard["start"]]), score))
        return results

    def search_chunks(self, query_vector, *, limit=50, source_domain=None):
        return self._materialize(self.search_rows(query_vector, limit=limit, source_domain=source_domain,
                                                  products=False))

    def search_products(self, query_vector, *, limit=10, source_domain=None):
        return self._materialize(self.search_rows(query_vector, limit=limit, source_domain=source_domain))
