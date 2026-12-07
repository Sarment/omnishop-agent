"""Stream and slice real human search queries from HuggingFace tasksource/esci."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable

_NEGATION_RE = re.compile(r"\b(?:without|no|not|non|free|except|minus|instead of)\b", re.I)
_NUMERIC_SPEC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mm|cm|m|in|inch|inches|ft|oz|ml|l|g|kg|lb|gb|tb|mb|w|v|mah|hz|pack|ct|count|pc|pcs)?\b"
    r"|\b(?:iphone|ipad|macbook|pixel|galaxy|ps\d|xbox|usb[-\s]*c|hdmi|a\d{4}|wh-\w+)\b",
    re.I,
)


def classify_esci_slice(query: str) -> str:
    """Categorize a real human ESCI query into interpretable capability slices."""
    text = (query or "").strip()
    tokens = text.split()
    if _NEGATION_RE.search(text):
        return "negation_or_exclusion"
    if _NUMERIC_SPEC_RE.search(text):
        return "numeric_or_spec"
    if len(tokens) <= 3:
        return "short_colloquial"
    if len(tokens) >= 6:
        return "long_descriptive"
    return "general"


def build_balanced_esci_sample(
    rows: Iterable[dict[str, Any]],
    *,
    target_queries: int = 500,
    min_candidates: int = 8,
    seed: int = 20261208,
    max_raw_rows: int = 180_000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group streamed US ESCI rows by query_id and sample a balanced multi-slice benchmark."""
    grouped: dict[str, dict[str, Any]] = {}
    scanned = 0
    for row in rows:
        scanned += 1
        if scanned > max_raw_rows and len(grouped) >= target_queries * 3:
            break
        if row.get("product_locale") != "us" or int(row.get("small_version") or 0) != 1:
            continue
        qid = str(row.get("query_id") or "")
        qtext = str(row.get("query") or "").strip()
        pid = str(row.get("product_id") or "").strip()
        label = str(row.get("esci_label") or "").strip()
        if not qid or not qtext or not pid or label not in {"Exact", "Substitute", "Complement", "Irrelevant"}:
            continue
        bucket = grouped.setdefault(
            qid,
            {
                "query_id": f"esci-{qid}",
                "query": qtext,
                "query_slice": classify_esci_slice(qtext),
                "split": "esci_us",
                "candidates": {},
                "products": {},
            },
        )
        bucket["candidates"][pid] = label
        if pid not in bucket["products"]:
            bucket["products"][pid] = {
                "product_id": pid,
                "title": str(row.get("product_title") or "")[:400],
                "description": str(row.get("product_description") or "")[:600],
                "bullet_point": str(row.get("product_bullet_point") or "")[:500],
                "brand": str(row.get("product_brand") or "")[:120],
                "color": str(row.get("product_color") or "")[:80],
            }
        # Early break once we have plenty of diverse queries across all slices.
        if scanned >= 45_000 and len(grouped) >= target_queries * 4:
            slice_counts = defaultdict(int)
            for g in grouped.values():
                if len(g["candidates"]) >= min_candidates:
                    slice_counts[g["query_slice"]] += 1
            if all(slice_counts[s] >= target_queries // 3 for s in ("negation_or_exclusion", "numeric_or_spec", "short_colloquial", "long_descriptive")):
                break

    eligible: list[dict[str, Any]] = []
    for entry in grouped.values():
        cands = entry["candidates"]
        if len(cands) < min_candidates:
            continue
        if not any(lbl in {"Exact", "Substitute"} for lbl in cands.values()):
            continue
        eligible.append(entry)

    rng = random.Random(seed)
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in eligible:
        by_slice[item["query_slice"]].append(item)
    for lst in by_slice.values():
        lst.sort(key=lambda x: x["query_id"])
        rng.shuffle(lst)

    target_slices = ("negation_or_exclusion", "numeric_or_spec", "short_colloquial", "long_descriptive")
    per_slice = max(1, target_queries // len(target_slices))
    selected: list[dict[str, Any]] = []
    used_qids: set[str] = set()

    for sl in target_slices:
        take = by_slice.get(sl, [])[:per_slice]
        selected.extend(take)
        used_qids.update(x["query_id"] for x in take)

    if len(selected) < target_queries:
        leftover = [x for x in eligible if x["query_id"] not in used_qids]
        leftover.sort(key=lambda x: x["query_id"])
        rng.shuffle(leftover)
        selected.extend(leftover[: target_queries - len(selected)])

    selected = selected[:target_queries]
    queries_out: list[dict[str, Any]] = []
    corpus_map: dict[str, dict[str, Any]] = {}
    for entry in selected:
        queries_out.append(
            {
                "query_id": entry["query_id"],
                "query": entry["query"],
                "query_slice": entry["query_slice"],
                "split": "esci_us",
                "candidates": [
                    {"product_id": pid, "esci_label": lbl}
                    for pid, lbl in sorted(entry["candidates"].items())
                ],
            }
        )
        for pid, prod in entry["products"].items():
            corpus_map.setdefault(pid, prod)

    return queries_out, [corpus_map[k] for k in sorted(corpus_map)]


def build_esci_dataset_files(
    output_dir: Path,
    *,
    target_queries: int = 500,
    demo_queries: int = 100,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Download/stream tasksource/esci test split and write 500-query + 100-query demo bundles."""
    from datasets import load_dataset

    stream = load_dataset("tasksource/esci", split="test", streaming=True)
    queries, corpus = build_balanced_esci_sample(stream, target_queries=target_queries, seed=seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    q_path = output_dir / f"amazon_esci_us_{len(queries)}.jsonl"
    c_path = output_dir / f"amazon_esci_us_{len(queries)}_corpus.jsonl"

    q_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in queries) + "\n", encoding="utf-8")
    c_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in corpus) + "\n", encoding="utf-8")

    # Compact balanced subset for omnishop-agent/demo_data
    demo_n = min(demo_queries, len(queries))
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in queries:
        by_slice[q["query_slice"]].append(q)
    demo_selected: list[dict[str, Any]] = []
    per_sl = max(1, demo_n // 4)
    used: set[str] = set()
    for sl in ("negation_or_exclusion", "numeric_or_spec", "short_colloquial", "long_descriptive"):
        chunk = by_slice.get(sl, [])[:per_sl]
        demo_selected.extend(chunk)
        used.update(x["query_id"] for x in chunk)
    for q in queries:
        if len(demo_selected) >= demo_n:
            break
        if q["query_id"] not in used:
            demo_selected.append(q)
            used.add(q["query_id"])
    demo_pids = {c["product_id"] for q in demo_selected for c in q["candidates"]}
    demo_corpus = [p for p in corpus if p["product_id"] in demo_pids]

    dq_path = output_dir / f"amazon_esci_us_{demo_n}.jsonl"
    dc_path = output_dir / f"amazon_esci_us_{demo_n}_corpus.jsonl"
    dq_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in demo_selected) + "\n", encoding="utf-8")
    dc_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in demo_corpus) + "\n", encoding="utf-8")

    slice_dist = dict(defaultdict(int))
    for q in queries:
        slice_dist[q["query_slice"]] = slice_dist.get(q["query_slice"], 0) + 1
    return {
        "queries_file": str(q_path),
        "corpus_file": str(c_path),
        "queries": len(queries),
        "corpus_products": len(corpus),
        "slices": slice_dist,
        "demo_queries_file": str(dq_path),
        "demo_corpus_file": str(dc_path),
        "demo_corpus_products": len(demo_corpus),
    }
