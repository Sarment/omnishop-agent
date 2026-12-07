"""Reviewed catalog domain exclusion loaders for runtime retrieval."""

import json
from pathlib import Path


def in_source_domain(product, overrides):
    """Membership for a source-domain recommendation index; exact ID lookup is unaffected."""
    return overrides.get(product["parent_asin"]) != product["source_domain"]


def load_domain_exclusions(path):
    entries = load_review_entries(path)
    return {entry["product_id"]: entry["exclude_from_source_domain"] for entry in entries}


def load_review_entries(path):
    payload = json.loads(Path(path).read_text())
    entries = payload["entries"]
    if base := payload.get("base"):
        original = json.loads(Path(path).with_name(base).read_text())
        if original.get("base"):
            raise ValueError("Review overrides support one base layer")
        entries = original["entries"] + entries
    if len({entry["product_id"] for entry in entries}) != len(entries):
        raise ValueError("Duplicate reviewed product ID")
    return entries
