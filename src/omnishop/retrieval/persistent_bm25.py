"""Compact persistent BM25 indexes for the frozen catalog shards."""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import heapq
import json
import math
from pathlib import Path
import pickle
import time

from omnishop.retrieval.bm25 import TOKEN_RE


def _tokens(text):
    return TOKEN_RE.findall(text.lower())


def build(root: Path, output: Path, *, dimensions: int, model_sha256: str):
    output.mkdir(parents=True, exist_ok=True)
    summary = {"version": 1, "root": str(root), "dimensions": dimensions,
               "model_sha256": model_sha256, "domains": {}}
    for domain_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        started = time.perf_counter()
        postings = defaultdict(list)
        lengths = []
        pointers = []
        for shard_path in sorted(domain_dir.glob("*.npz")):
            import numpy as np
            with np.load(shard_path, allow_pickle=False) as payload:
                rows = [json.loads(raw) for raw in payload["chunks_jsonl"].tobytes().splitlines()]
            for row_index, row in enumerate(rows):
                counts = Counter(_tokens(row["text"]))
                doc_id = len(pointers)
                lengths.append(sum(counts.values()))
                pointers.append((str(shard_path.relative_to(root)), row_index, row["parent_asin"], row["document_id"]))
                for term, frequency in counts.items():
                    postings[term].append((doc_id, frequency))
        payload = {
            "domain": domain_dir.name, "documents": len(pointers),
            "average_length": sum(lengths) / max(len(lengths), 1),
            "lengths": lengths, "pointers": pointers,
            "document_frequency": {term: len(rows) for term, rows in postings.items()},
            "postings": dict(postings),
        }
        path = output / f"{domain_dir.name}.pkl.gz"
        temporary = path.with_suffix(".tmp")
        with gzip.open(temporary, "wb", compresslevel=6) as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
        summary["domains"][domain_dir.name] = {
            "documents": len(pointers), "terms": len(postings), "path": path.name,
            "seconds": round(time.perf_counter() - started, 2), "bytes": path.stat().st_size,
        }
        print(domain_dir.name, summary["domains"][domain_dir.name], flush=True)
    summary["documents"] = sum(row["documents"] for row in summary["domains"].values())
    temporary_manifest = output / "manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(output / "manifest.json")
    return summary


class PersistentBM25:
    def __init__(self, manifest: Path, *, root: Path | None = None, k1=1.2, b=0.75):
        self.manifest = json.loads(manifest.read_text())
        self.root = root if root is not None else Path(self.manifest["root"])
        self.directory = manifest.parent
        self.k1, self.b = k1, b
        self._cache = {}

    def _load(self, domain):
        if domain not in self.manifest["domains"]:
            return None
        if domain not in self._cache:
            with gzip.open(self.directory / self.manifest["domains"][domain]["path"], "rb") as handle:
                self._cache[domain] = pickle.load(handle)
        return self._cache[domain]

    def _materialize(self, payload, pointer):
        import numpy as np
        shard_path, row_index, _, _ = payload["pointers"][pointer]
        with np.load(self.root / shard_path, allow_pickle=False) as values:
            row = json.loads(values["chunks_jsonl"].tobytes().splitlines()[row_index])
        return row

    def _rank(self, query, domain, limit, *, products=False, allowed_product_ids=None):
        if limit < 1:
            raise ValueError("limit must be positive")
        payload = self._load(domain)
        if payload is None:
            return None, []
        terms = sorted(set(_tokens(query)))
        total = payload["documents"]
        scores = defaultdict(float)
        for term in terms:
            df = payload["document_frequency"].get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            for pointer, frequency in payload["postings"][term]:
                if allowed_product_ids is not None and payload["pointers"][pointer][2] not in allowed_product_ids:
                    continue
                length = payload["lengths"][pointer]
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / max(payload["average_length"], 1e-9)
                )
                scores[pointer] += idf * frequency * (self.k1 + 1) / denominator
        if products:
            best = {}
            for pointer, score in scores.items():
                asin = payload["pointers"][pointer][2]
                if asin not in best or (-score, pointer) < (-best[asin][1], best[asin][0]):
                    best[asin] = (pointer, score)
            items = best.values()
        else:
            items = scores.items()
        return payload, heapq.nsmallest(limit, items, key=lambda item: (-item[1], item[0]))

    def search(self, query, *, domain, limit=50):
        payload, ranked = self._rank(query, domain, limit)
        return [(self._materialize(payload, pointer), score) for pointer, score in ranked]

    def search_product_ids(self, query, *, domain, limit=50, allowed_product_ids=None):
        payload, ranked = self._rank(query, domain, limit, products=True, allowed_product_ids=allowed_product_ids)
        return [payload["pointers"][pointer][2] for pointer, _ in ranked]
