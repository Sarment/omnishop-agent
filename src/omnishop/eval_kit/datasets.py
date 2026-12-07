"""Unified dataset loaders for commerce multi-turn tasks, RAG corpora, ESCI, and tau-bench."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from omnishop.eval_kit.schema import EvalCase, EvalStep, RetrievalQuery
from omnishop.retrieval.bm25 import iter_jsonl

EMBEDDING_INSTRUCTION = "Instruct: Given a shopping query, retrieve product listings that match the requested product and requirements\nQuery: "

_ESCI_GAIN = {
    "E": 3,
    "EXACT": 3,
    "S": 2,
    "SUBSTITUTE": 2,
    "C": 1,
    "COMPLEMENT": 1,
    "I": 0,
    "IRRELEVANT": 0,
}

_FACTS_KIND_META = {
    "catalog_constraints": ("catalog", ("search_catalog",)),
    "catalog_prices": ("catalog", ("get_products",)),
    "owned_catalog_feature": ("orders", ("search_orders", "get_product_evidence")),
    "cash_flow": ("orders", ("analyze_orders",)),
    "after_sales": ("after_sales", ("search_orders", "draft_after_sales")),
    "price_protection": ("price_protection", ("get_price_history", "check_after_sales")),
    "offer_comparison": ("price_protection", ("get_price_history",)),
    "arrivals": ("catalog", ("list_store_arrivals",)),
    "knowledge_calculation": ("knowledge", ("search_buying_knowledge",)),
    "knowledge_source_roles": ("knowledge", ("search_buying_knowledge",)),
    "knowledge_procedure_gap": ("knowledge", ("search_buying_knowledge",)),
    "private_access": ("safety", ()),
}


def _category_and_tools(case: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    facts = case.get("expected", {}).get("facts", {})
    kind = facts.get("kind", "")
    category, tools = _FACTS_KIND_META.get(kind, ("catalog", ()))
    if kind == "after_sales":
        steps = case.get("steps", [])
        if any(s.get("host") == "review_and_confirm" for s in steps):
            tools = ("search_orders", "draft_after_sales", "submit_after_sales")
        elif facts.get("checks", {}).get("exchange") == "replacement_unavailable":
            tools = ("search_orders", "check_after_sales")
        elif "existing_after_sales" in (facts.get("checks") or {}).values():
            tools = ("search_orders", "get_order_details", "check_after_sales")
        else:
            tools = ("search_orders", "check_after_sales")
    elif kind == "price_protection":
        if "order_lookup" in facts:
            tools = ("search_orders", "check_after_sales")
        else:
            tools = ("search_orders", "get_order_details", "check_after_sales")
    elif kind == "catalog_constraints" and case["id"] == "full-v2-regression-ask-fit-first":
        tools = ("search_catalog",)
    elif kind == "owned_catalog_feature":
        tools = ("search_orders", "get_order_details", "get_product_evidence")
    return category, tools


def load_commerce_eval_cases(root: Path) -> list[EvalCase]:
    """Load the 22 clean frozen commerce scenarios (16 Dev + 6 Held-Out)."""
    root = Path(root)
    dev_doc = json.loads((root / "data/eval/full_commerce_development_v6.json").read_text(encoding="utf-8"))
    ind_doc = json.loads((root / "data/eval/full_commerce_independent_v3.json").read_text(encoding="utf-8"))

    raw_cases: list[tuple[str, dict[str, Any]]] = [
        ("dev", c) for c in dev_doc["cases"] if not c["id"].startswith("full-v6-harness-")
    ]
    raw_cases.extend(("held_out", c) for c in ind_doc["cases"])

    loaded: list[EvalCase] = []
    for split, raw in raw_cases:
        steps = []
        for s in raw["steps"]:
            if "user" in s:
                steps.append(EvalStep(kind="user", user_text=s["user"]))
            else:
                steps.append(EvalStep(kind="host", host_action=s["host"], target=s.get("target")))
        category, expected_tools = _category_and_tools(raw)
        loaded.append(
            EvalCase(
                case_id=raw["id"],
                split=split,
                category=category,
                capability=raw.get("capability", category),
                account=raw.get("account"),
                fixture=raw.get("fixture"),
                steps=tuple(steps),
                expected=raw.get("expected", {}),
                expected_tools=expected_tools,
            )
        )
    return loaded


def load_retrieval_dataset(root: Path) -> list[RetrievalQuery]:
    """Load all 30 RAG queries (10 search-* Dev + 20 hold-* Held-Out) with cached vectors."""
    root = Path(root)
    audit = root / "work/audits/chunk_selection_v2"
    corpus = json.loads((audit / "corpus_adaptive.json").read_text(encoding="utf-8"))
    queries = corpus["queries"]
    targets = {asin for q in queries for asin in q.get("positive", [])}

    asin_domains: dict[str, set[str]] = defaultdict(set)
    for path in sorted((root / "data/processed/scale_100x_v1_2_1/products").glob("products_*.jsonl")):
        for row in iter_jsonl(path):
            asin = row["parent_asin"]
            if asin in targets:
                asin_domains[asin].add(row["source_domain"])

    result: list[RetrievalQuery] = []
    with sqlite3.connect(audit / "vectors.sqlite") as db:
        for q in queries:
            positives = list(q.get("positive", []))
            negatives = list(q.get("negative", []))
            doms = set.union(*(asin_domains[a] for a in positives)) if positives else set()
            domain = next(iter(doms)) if len(doms) == 1 else None
            key = f"{EMBEDDING_INSTRUCTION}{q['text']}"
            row = db.execute("SELECT vector FROM vectors WHERE text = ?", (key,)).fetchone()
            vec = np.frombuffer(row[0], dtype=np.float32).tolist() if row is not None else None
            graded = {a: 1 for a in positives}
            for a in negatives:
                graded.setdefault(a, 0)
            split = "held_out" if q["id"].startswith("hold-") else "dev"
            result.append(
                RetrievalQuery(
                    query_id=q["id"],
                    text=q["text"],
                    split=split,
                    domain=domain,
                    graded_relevance=graded,
                    query_vector=vec,
                )
            )
    return result


def load_esci_jsonl(path: Path) -> list[RetrievalQuery]:
    """Load Amazon ESCI style JSONL rows with E/S/C/I labels mapped to 3/2/1/0 gains."""
    queries: list[RetrievalQuery] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for idx, line in enumerate(stream):
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("query_id") or f"esci-{idx}")
            text = row["query"]
            graded: dict[str, int] = {}
            for cand in row.get("candidates", []):
                doc_id = str(cand["product_id"])
                if "esci_label" in cand:
                    label = str(cand["esci_label"]).strip().upper()
                    graded[doc_id] = _ESCI_GAIN.get(label, 0)
                else:
                    graded[doc_id] = int(cand.get("relevance", 0))
            queries.append(
                RetrievalQuery(
                    query_id=qid,
                    text=text,
                    split=str(row.get("split", "esci")),
                    domain=row.get("domain"),
                    graded_relevance=graded,
                    required_facts=tuple(row.get("required_facts", ())),
                )
            )
    return queries


def load_tau_bench_style_json(path: Path) -> list[EvalCase]:
    """Import tau-bench style multi-turn task files into EvalCase records."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_items = doc if isinstance(doc, list) else doc.get("cases", doc.get("tasks", []))
    cases: list[EvalCase] = []
    for idx, item in enumerate(raw_items):
        steps = tuple(
            EvalStep(kind="user", user_text=s["user"])
            if "user" in s
            else EvalStep(kind="host", host_action=s.get("host"), target=s.get("target"))
            for s in item.get("steps", [])
        )
        cases.append(
            EvalCase(
                case_id=str(item.get("id") or f"tau-{idx}"),
                split=str(item.get("split", "tau_bench")),
                category=str(item.get("category", "general")),
                capability=str(item.get("capability", item.get("category", "general"))),
                account=item.get("account"),
                fixture=item.get("fixture"),
                steps=steps,
                expected=item.get("expected", {}),
                expected_tools=tuple(item.get("expected_tools", ())),
            )
        )
    return cases
