from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, TextIO


METADATA_FIELDS = (
    "main_category",
    "title",
    "average_rating",
    "rating_number",
    "features",
    "description",
    "price",
    "images",
    "videos",
    "store",
    "categories",
    "details",
    "parent_asin",
    "bought_together",
)


def has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in {"none", "null", "nan"}
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) > 0
    if isinstance(value, float) and math.isnan(value):
        return False
    return True


def parse_details(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def parse_price(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        cleaned = value.strip().replace("$", "").replace(",", "")
        if cleaned.lower() in {"", "none", "null", "nan"}:
            return None
        try:
            result = float(cleaned)
        except ValueError:
            return None
    else:
        return None
    return result if math.isfinite(result) and result >= 0 else None


def category_depth(value: Any) -> int | None:
    if not isinstance(value, list) or not value:
        return None
    if all(isinstance(item, str) for item in value):
        return len(value)
    paths = [item for item in value if isinstance(item, list)]
    return max((len(path) for path in paths), default=None)


@dataclass
class PriceStats:
    count: int = 0
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def add(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def export(self) -> dict[str, float | int | None]:
        return {
            "count": self.count,
            "mean": self.total / self.count if self.count else None,
            "min": self.minimum,
            "max": self.maximum,
        }


@dataclass
class MetadataAudit:
    domain: str
    total_records: int = 0
    malformed_records: int = 0
    field_presence: Counter[str] = field(default_factory=Counter)
    detail_keys: Counter[str] = field(default_factory=Counter)
    category_depths: Counter[int] = field(default_factory=Counter)
    content_eligible: int = 0
    budget_recommendation_eligible: int = 0
    duplicate_parent_asins: int = 0
    _seen_parent_asins: set[str] = field(default_factory=set, repr=False)
    _price_stats: PriceStats = field(default_factory=PriceStats, repr=False)

    def add(self, record: dict[str, Any]) -> None:
        self.total_records += 1
        for name in METADATA_FIELDS:
            if has_value(record.get(name)):
                self.field_presence[name] += 1

        details = parse_details(record.get("details"))
        self.detail_keys.update(str(key).strip() for key in details if str(key).strip())

        depth = category_depth(record.get("categories"))
        if depth is not None:
            self.category_depths[depth] += 1

        parent_asin = record.get("parent_asin")
        if has_value(parent_asin):
            parent_asin = str(parent_asin)
            if parent_asin in self._seen_parent_asins:
                self.duplicate_parent_asins += 1
            else:
                self._seen_parent_asins.add(parent_asin)

        price = parse_price(record.get("price"))
        if price is not None:
            self._price_stats.add(price)

        has_identity = has_value(record.get("title")) and has_value(record.get("main_category"))
        has_content = any(
            (
                has_value(record.get("features")),
                has_value(record.get("description")),
                bool(details),
            )
        )
        if has_identity and has_content:
            self.content_eligible += 1
            if price is not None:
                self.budget_recommendation_eligible += 1

    def export(self, top_detail_keys: int = 100) -> dict[str, Any]:
        total = self.total_records
        return {
            "domain": self.domain,
            "total_records": total,
            "malformed_records": self.malformed_records,
            "field_presence_count": dict(self.field_presence),
            "field_presence_rate": {
                name: self.field_presence[name] / total if total else 0.0
                for name in METADATA_FIELDS
            },
            "content_eligible_count": self.content_eligible,
            "content_eligible_rate": self.content_eligible / total if total else 0.0,
            "budget_recommendation_eligible_count": self.budget_recommendation_eligible,
            "budget_recommendation_eligible_rate": (
                self.budget_recommendation_eligible / total if total else 0.0
            ),
            "price": self._price_stats.export(),
            "duplicate_parent_asins": self.duplicate_parent_asins,
            "unique_parent_asins": len(self._seen_parent_asins),
            "category_depth_distribution": {
                str(depth): count for depth, count in sorted(self.category_depths.items())
            },
            "top_detail_keys": self.detail_keys.most_common(top_detail_keys),
        }


def open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def read_jsonl(lines: Iterable[str], audit: MetadataAudit, limit: int | None = None) -> None:
    for line_number, line in enumerate(lines, start=1):
        if limit is not None and audit.total_records >= limit:
            break
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            audit.malformed_records += 1
            continue
        if not isinstance(record, dict):
            audit.malformed_records += 1
            continue
        audit.add(record)


def run_audit(input_path: Path, domain: str, limit: int | None = None) -> dict[str, Any]:
    audit = MetadataAudit(domain=domain)
    with open_text(input_path) as handle:
        read_jsonl(handle, audit, limit=limit)
    return audit.export()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit Amazon Reviews 2023 item metadata.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_audit(args.input, args.domain, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audited {report['total_records']} records for {args.domain}: {args.output}")


if __name__ == "__main__":
    main()

