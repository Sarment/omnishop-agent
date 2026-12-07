from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from omnishop.data.audit import has_value, parse_details, parse_price


KEY_ALIASES = {
    "item weight": "weight",
    "product weight": "weight",
    "net weight": "weight",
    "product dimensions": "dimensions",
    "package dimensions": "package_dimensions",
    "brand name": "brand",
    "manufacturer": "manufacturer",
    "material": "material",
    "color": "color",
    "size": "size",
}

UNIT_ALIASES = {
    "pound": "lb",
    "pounds": "lb",
    "lb": "lb",
    "lbs": "lb",
    "ounce": "oz",
    "ounces": "oz",
    "oz": "oz",
    "gram": "g",
    "grams": "g",
    "g": "g",
    "kilogram": "kg",
    "kilograms": "kg",
    "kg": "kg",
    "inch": "in",
    "inches": "in",
    "in": "in",
    "centimeter": "cm",
    "centimeters": "cm",
    "cm": "cm",
    "millimeter": "mm",
    "millimeters": "mm",
    "mm": "mm",
}

MEASUREMENT_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-z]+)\s*$")
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def canonical_key(value: str) -> str:
    compact = " ".join(value.strip().lower().split())
    if compact in KEY_ALIASES:
        return KEY_ALIASES[compact]
    return NON_ALNUM_RE.sub("_", compact).strip("_") or "unknown_attribute"


def parse_measurement(value: Any) -> tuple[float | None, str | None]:
    if not isinstance(value, str):
        return None, None
    match = MEASUREMENT_RE.fullmatch(value)
    if not match:
        return None, None
    unit = UNIT_ALIASES.get(match.group(2).lower())
    if unit is None:
        return None, None
    return float(match.group(1)), unit


def normalize_text_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if has_value(item)]


def category_path_with_source(value: Any, main_category: Any) -> tuple[list[str], str]:
    if isinstance(value, list) and value:
        if all(isinstance(item, str) for item in value):
            return [item.strip() for item in value if item.strip()], "categories"
        paths = [item for item in value if isinstance(item, list)]
        if paths:
            longest = max(paths, key=len)
            return [str(item).strip() for item in longest if has_value(item)], "categories"
    return ([str(main_category).strip()], "main_category") if has_value(main_category) else ([], "source_domain")


def category_path(value: Any, main_category: Any) -> list[str]:
    return category_path_with_source(value, main_category)[0]


def catalog_scope(record: dict[str, Any], source_domain: str) -> str:
    """Route mixed-domain records without deleting their traceable Silver row."""
    if source_domain != "Movies_and_TV":
        return "primary_catalog"
    main_category = record.get("main_category")
    categories = record.get("categories")
    flat_categories: list[str] = []
    if isinstance(categories, list):
        for item in categories:
            if isinstance(item, str):
                flat_categories.append(item)
            elif isinstance(item, list):
                flat_categories.extend(str(value) for value in item)
    if main_category == "Prime Video" or "Prime Video" in flat_categories:
        return "digital_content_quarantine"
    if main_category == "Movies & TV" or "Movies & TV" in flat_categories:
        return "primary_catalog"
    return "out_of_domain_quarantine"


def normalize_attributes(details: dict[str, Any]) -> list[dict[str, Any]]:
    attributes = []
    for original_name, original_value in details.items():
        numeric, unit = parse_measurement(original_value)
        original_name_text = str(original_name)
        canonical_name = canonical_key(original_name_text)
        raw_key = NON_ALNUM_RE.sub("_", original_name_text.strip().lower()).strip("_")
        normalized = canonical_name != raw_key or numeric is not None
        attributes.append(
            {
                "canonical_name": canonical_name,
                "value_text": str(original_value) if original_value is not None else None,
                "value_numeric": numeric,
                "unit": unit,
                "original_name": original_name_text,
                "original_value": original_value,
                "confidence": 1.0,
                "provenance_status": "normalized" if normalized or canonical_name else "observed",
            }
        )
    return attributes


def to_silver(record: dict[str, Any], source_domain: str) -> dict[str, Any] | None:
    parent_asin = record.get("parent_asin")
    if not has_value(parent_asin):
        return None

    features = normalize_text_list(record.get("features"))
    description = normalize_text_list(record.get("description"))
    details = parse_details(record.get("details"))
    price = parse_price(record.get("price"))
    title = str(record["title"]).strip() if has_value(record.get("title")) else None
    main_category = (
        str(record["main_category"]).strip() if has_value(record.get("main_category")) else None
    )
    normalized_category_path, category_path_source = category_path_with_source(record.get("categories"), main_category)
    category_path_fallback = not normalized_category_path
    if category_path_fallback:
        normalized_category_path = [source_domain.replace("_", " ")]
        category_path_source = "source_domain"
    # source_domain is an observed catalog partition, so missing main_category
    # should not discard an otherwise answerable product.
    scope = catalog_scope(record, source_domain)
    retrieval_qa = bool(
        scope == "primary_catalog" and title and (features or description or details)
    )
    budget_recommendation = retrieval_qa and price is not None
    reasons = []
    if not title:
        reasons.append("missing_title")
    if not main_category:
        reasons.append("missing_main_category")
    if not (features or description or details):
        reasons.append("missing_product_content")
    if price is None:
        reasons.append("missing_or_invalid_price")
    if scope == "digital_content_quarantine":
        reasons.append("excluded_digital_content")
    elif scope == "out_of_domain_quarantine":
        reasons.append("excluded_cross_category_contamination")

    provenance = {
        name: {"status": "observed", "source_field": name, "transformation": None}
        for name in (
            "parent_asin",
            "title",
            "main_category",
            "store",
            "features",
            "description",
            "average_rating",
            "rating_number",
        )
        if has_value(record.get(name))
    }
    if price is not None:
        provenance["price"] = {
            "status": "normalized",
            "source_field": "price",
            "transformation": "parsed_nonnegative_usd",
        }
    provenance["category_path"] = {
        "status": "normalized",
        "source_field": category_path_source,
        "transformation": {
            "source_domain": "source_domain_label_fallback",
            "main_category": "main_category_label_fallback",
            "categories": "longest_observed_category_path",
        }[category_path_source],
    }
    provenance["catalog_scope"] = {
        "status": "normalized",
        "source_field": "main_category",
        "transformation": "movies_tv_mixed_domain_scope_policy_v1",
    }

    return {
        "parent_asin": str(parent_asin),
        "source_domain": source_domain,
        "catalog_scope": scope,
        "title": title,
        "main_category": main_category,
        "category_path": normalized_category_path,
        "store": str(record["store"]).strip() if has_value(record.get("store")) else None,
        "features": features,
        "description": description,
        "price": price,
        "currency": "USD" if price is not None else None,
        "average_rating": record.get("average_rating") if isinstance(record.get("average_rating"), (int, float)) else None,
        "rating_number": record.get("rating_number") if isinstance(record.get("rating_number"), int) else None,
        "attributes": normalize_attributes(details),
        "provenance": provenance,
        "eligibility": {
            "retrieval_qa": retrieval_qa,
            "budget_recommendation": budget_recommendation,
            "reason_codes": reasons,
        },
    }


def build_gold_documents(product: dict[str, Any], generated_at: str) -> list[dict[str, Any]]:
    if not product["eligibility"]["retrieval_qa"]:
        return []
    product_id = product["parent_asin"]
    category = " > ".join(product["category_path"])
    overview_parts = [
        f"Title: {product['title']}",
        f"Category: {category}" if category else None,
        f"Store: {product['store']}" if product["store"] else None,
        f"Price: USD {product['price']:.2f}" if product["price"] is not None else None,
        "Features: " + "; ".join(product["features"]) if product["features"] else None,
        "Description: " + " ".join(product["description"]) if product["description"] else None,
    ]
    base_metadata = {
        "source_domain": product["source_domain"],
        "category_path": product["category_path"],
        "store": product["store"],
        "price": product["price"],
        "currency": product["currency"],
        "retrieval_qa": True,
        "budget_recommendation": product["eligibility"]["budget_recommendation"],
    }
    documents = [
        {
            "document_id": f"{product_id}:overview:v1",
            "parent_asin": product_id,
            "document_type": "product_overview",
            "text": "\n".join(part for part in overview_parts if part),
            "metadata": base_metadata,
            "provenance_ref": f"silver:{product_id}",
            "schema_version": "1.0.0",
            "generated_at": generated_at,
        }
    ]
    if product["attributes"]:
        attribute_lines = [
            f"{attribute['canonical_name']}: {attribute['value_text']}"
            for attribute in product["attributes"]
            if attribute["value_text"]
        ]
        if attribute_lines:
            documents.append(
                {
                    "document_id": f"{product_id}:attributes:v1",
                    "parent_asin": product_id,
                    "document_type": "product_attributes",
                    "text": f"Title: {product['title']}\n" + "\n".join(attribute_lines),
                    "metadata": base_metadata,
                    "provenance_ref": f"silver:{product_id}",
                    "schema_version": "1.0.0",
                    "generated_at": generated_at,
                }
            )
    return documents


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if isinstance(record, dict):
                    yield record


def process_pilot(input_dir: Path, silver_output: Path, gold_output: Path) -> dict[str, int]:
    silver_output.parent.mkdir(parents=True, exist_ok=True)
    gold_output.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    counts = {"raw": 0, "silver": 0, "gold": 0, "rejected_missing_parent_asin": 0}
    with silver_output.open("w", encoding="utf-8") as silver_handle, gold_output.open(
        "w", encoding="utf-8"
    ) as gold_handle:
        for path in sorted(input_dir.glob("meta_*.jsonl")):
            source_domain = path.stem.removeprefix("meta_")
            for record in iter_jsonl(path):
                counts["raw"] += 1
                product = to_silver(record, source_domain)
                if product is None:
                    counts["rejected_missing_parent_asin"] += 1
                    continue
                silver_handle.write(json.dumps(product, ensure_ascii=False) + "\n")
                counts["silver"] += 1
                for document in build_gold_documents(product, generated_at):
                    gold_handle.write(json.dumps(document, ensure_ascii=False) + "\n")
                    counts["gold"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize pilot metadata into Silver and Gold JSONL.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/interim/pilot"))
    parser.add_argument("--silver", type=Path, default=Path("data/processed/pilot/products.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/processed/pilot/catalog_documents.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("work/audits/normalization.json"))
    args = parser.parse_args()
    counts = process_pilot(args.input_dir, args.silver, args.gold)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()

