from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Iterable

def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    yield value


def context_prefix(product: dict[str, Any]) -> str:
    parts = [f"Product: {product['title']}"]
    if product.get("category_path"):
        parts.append("Category: " + " > ".join(product["category_path"]))
    if product.get("store"):
        parts.append(f"Store: {product['store']}")
    return "\n".join(parts)


def flatten_product(product: dict[str, Any]) -> str:
    parts = [context_prefix(product)]
    if product.get("price") is not None:
        parts.append(f"Price: {product['currency']} {product['price']:.2f}")
    if product.get("features"):
        parts.append("Features: " + "; ".join(product["features"]))
    if product.get("description"):
        parts.append("Description: " + " ".join(product["description"]))
    if product.get("attributes"):
        parts.append(
            "Attributes:\n"
            + "\n".join(
                f"{item['canonical_name']}: {item['value_text']}"
                for item in product["attributes"]
                if item.get("value_text")
            )
        )
    return "\n".join(parts)


def token_windows(text: str, size: int, overlap: int) -> list[str]:
    tokens = text.split()
    if len(tokens) <= size:
        return [text] if text.strip() else []
    step = max(1, size - overlap)
    return [" ".join(tokens[start : start + size]) for start in range(0, len(tokens), step) if tokens[start:start+size]]


def pack_sections(sections: list[str], limit: int) -> list[str]:
    packed: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for section in sections:
        section_tokens = len(section.split())
        if current and current_tokens + section_tokens > limit:
            packed.append("\n".join(current))
            current = []
            current_tokens = 0
        if section_tokens > limit:
            packed.extend(token_windows(section, limit, 0))
        else:
            current.append(section)
            current_tokens += section_tokens
    if current:
        packed.append("\n".join(current))
    return packed


def make_document(
    product: dict[str, Any], strategy: str, document_type: str, index: int, text: str
) -> dict[str, Any]:
    return {
        "document_id": f"{product['parent_asin']}:{strategy}:{document_type}:{index}:v1",
        "parent_asin": product["parent_asin"],
        "document_type": document_type,
        "text": text,
        "metadata": {
            "source_domain": product["source_domain"],
            "category_path": product["category_path"],
            "store": product.get("store"),
            "price": product.get("price"),
            "currency": product.get("currency"),
            "retrieval_qa": product["eligibility"]["retrieval_qa"],
            "budget_recommendation": product["eligibility"]["budget_recommendation"],
            "chunk_strategy": strategy,
        },
        "provenance_ref": f"silver:{product['parent_asin']}",
        "schema_version": "1.0.0",
    }


def chunks_for_product(
    product: dict[str, Any], strategy: str, config: dict[str, Any]
) -> list[dict[str, Any]]:
    if not product["eligibility"]["retrieval_qa"]:
        return []
    if strategy == "atomic_full":
        return [make_document(product, strategy, "all_fields", 0, flatten_product(product))]

    if strategy == "dual_view":
        overview_parts = [context_prefix(product)]
        if product.get("price") is not None:
            overview_parts.append(f"Price: {product['currency']} {product['price']:.2f}")
        if product.get("features"):
            overview_parts.append("Features: " + "; ".join(product["features"]))
        if product.get("description"):
            overview_parts.append("Description: " + " ".join(product["description"]))
        result = [make_document(product, strategy, "overview", 0, "\n".join(overview_parts))]
        attributes = [
            f"{item['canonical_name']}: {item['value_text']}"
            for item in product.get("attributes", [])
            if item.get("value_text")
        ]
        if attributes:
            result.append(
                make_document(
                    product, strategy, "attributes", 0,
                    context_prefix(product) + "\n" + "\n".join(attributes)
                )
            )
        return result

    if strategy == "fixed_256_overlap_32":
        windows = token_windows(
            flatten_product(product),
            config["fixed_window_tokens"],
            config["fixed_overlap_tokens"],
        )
        return [make_document(product, strategy, "fixed_window", index, text) for index, text in enumerate(windows)]

    if strategy == "field_aware_contextual":
        prefix = context_prefix(product)
        sections: list[tuple[str, list[str]]] = []
        identity = [prefix]
        if product.get("price") is not None:
            identity.append(f"Price: {product['currency']} {product['price']:.2f}")
        sections.append(("identity", ["\n".join(identity)]))
        if product.get("features"):
            feature_groups = pack_sections(
                [f"Feature: {item}" for item in product["features"]],
                config["field_description_tokens"],
            )
            sections.append(("features", feature_groups))
        if product.get("description"):
            description_windows = []
            for item in product["description"]:
                description_windows.extend(
                    token_windows(
                        item,
                        config["field_description_tokens"],
                        config["field_description_overlap"],
                    )
                )
            sections.append(("description", description_windows))
        attributes = [
            f"{item['canonical_name']}: {item['value_text']}"
            for item in product.get("attributes", [])
            if item.get("value_text")
        ]
        if attributes:
            sections.append(
                ("attributes", pack_sections(attributes, config["field_attribute_tokens"]))
            )

        documents = []
        for document_type, values in sections:
            for index, value in enumerate(values):
                text = value if document_type == "identity" else prefix + "\n" + value
                documents.append(make_document(product, strategy, document_type, index, text))
        return documents
    raise ValueError(f"Unknown chunk strategy: {strategy}")


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
    return ordered[index]


def build_strategy(
    products: list[dict[str, Any]], strategy: str, config: dict[str, Any], path: Path
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    token_counts = []
    document_types: Counter[str] = Counter()
    products_with_documents = set()
    with path.open("w", encoding="utf-8") as handle:
        for product in products:
            for document in chunks_for_product(product, strategy, config):
                handle.write(json.dumps(document, ensure_ascii=False) + "\n")
                # Chunk budgets above use whitespace-delimited tokens. Keep the
                # report on the same approximation so a 256-token window is
                # never misleadingly reported as larger by BM25's tokenizer.
                token_counts.append(len(document["text"].split()))
                document_types[document["document_type"]] += 1
                products_with_documents.add(document["parent_asin"])
    return {
        "strategy": strategy,
        "products": len(products_with_documents),
        "documents": len(token_counts),
        "documents_per_product": len(token_counts) / max(1, len(products_with_documents)),
        "document_types": dict(document_types),
        "token_counting": "whitespace_approximation",
        "tokens": {
            "p50": int(median(token_counts)) if token_counts else 0,
            "p95": percentile(token_counts, 0.95),
            "p99": percentile(token_counts, 0.99),
            "max": max(token_counts, default=0),
        },
        "index_bytes": path.stat().st_size,
        "path": str(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建并统计多种商品 chunk 策略。")
    parser.add_argument("--config", type=Path, default=Path("configs/chunk_experiment.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/chunk_experiment"))
    parser.add_argument("--report", type=Path, default=Path("work/experiments/chunk_build.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    products = list(iter_jsonl(Path(config["input_products"])))
    reports = []
    for strategy in config["strategies"]:
        print(f"构建 chunk 策略：{strategy}", flush=True)
        reports.append(
            build_strategy(products, strategy, config, args.output_dir / f"{strategy}.jsonl")
        )
    result = {"config": config, "reports": reports}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(reports, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

