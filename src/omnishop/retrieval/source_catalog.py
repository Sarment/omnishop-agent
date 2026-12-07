"""Build local recommendation candidates with reviewed source-domain exclusions."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from omnishop.data.catalog_review_overrides import in_source_domain, load_domain_exclusions
from omnishop.data.normalize import build_gold_documents
from omnishop.retrieval.bm25 import BM25Index, iter_jsonl
from omnishop.pricing import catalog_price_minor


def recommendation_documents(products, source_domain, exclusions):
    """Apply domain membership before the search index and its top-k are built."""
    generated_at = datetime.now(timezone.utc).isoformat()
    for product in products:
        if product.get('price') is not None and catalog_price_minor(product['price']) is None:
            continue  # Malformed price must not crash temporary indexing or enter recommendations.
        if (
            product["source_domain"] == source_domain
            and product.get("catalog_scope", "primary_catalog") == "primary_catalog"
            and isinstance(product.get('eligibility'), dict)
            and product['eligibility'].get('retrieval_qa') is True
            and in_source_domain(product, exclusions)
        ):
            # The local index is ephemeral. Silver carries the underlying provenance.
            yield from build_gold_documents(product, generated_at=generated_at)


def lookup_product(products, product_id):
    return next((product for product in products if product["parent_asin"] == product_id), None)


def search_source_catalog(products, source_domain, exclusions, query, limit):
    if limit < 1:
        raise ValueError("limit must be positive")
    documents = list(recommendation_documents(products, source_domain, exclusions))
    seen = set()
    results = []
    for doc, score in BM25Index(documents).search(query, limit=len(documents)):
        asin = doc["parent_asin"]
        if asin in seen:
            continue
        seen.add(asin)
        results.append({"product_id": asin, "score": score, "document_id": doc["document_id"]})
        if len(results) == limit:
            break
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    search = commands.add_parser("search")
    search.add_argument("--domain", required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--overrides", type=Path, default=Path("configs/catalog_review_overrides_v2.json"))
    lookup = commands.add_parser("lookup")
    lookup.add_argument("--product-id", required=True)
    args = parser.parse_args()
    paths = sorted(args.products_dir.glob("products_*.jsonl"))
    if not paths:
        parser.error("No Silver product files in --products-dir")
    if args.action == "lookup":
        products = (row for path in paths for row in iter_jsonl(path))
        result = lookup_product(products, args.product_id)
    else:
        matches = [path for path in paths if path.stem == f"products_{args.domain}"]
        if not matches:
            parser.error("No Silver file for --domain")
        result = search_source_catalog(
            iter_jsonl(matches[0]), args.domain, load_domain_exclusions(args.overrides), args.query, args.limit,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
