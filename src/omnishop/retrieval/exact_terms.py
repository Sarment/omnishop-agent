"""Boundary-aware exact-term retrieval for model and specification tokens."""

import re

def evidence_fields(product):
    if product.get("title"):
        yield "title", product["title"]
    for field in ("features", "description"):
        yield from ((f"{field}.{i}", text) for i, text in enumerate(product.get(field, [])))
    for i, attribute in enumerate(product.get("attributes", [])):
        if attribute.get("value_text"):
            yield f"attributes.{i}", f"{attribute['canonical_name']}: {attribute['value_text']}"


def normalize_term(value):
    return re.sub(r"\s+", " ", str(value).strip().casefold())


def search_exact_terms(rows, terms, limit=100):
    """Rank rows by distinct exact terms found in their product evidence.

    This channel deliberately does not use descriptions from another product or
    infer numeric ranges. It is a recall signal for explicit model/spec tokens.
    """
    wanted = [normalize_term(term) for term in terms if normalize_term(term)]
    if not wanted:
        return []
    ranked = []
    for row in rows:
        text = "\n".join(value for _, value in evidence_fields(row)).casefold()
        hits = [term for term in wanted if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text)]
        if hits:
            ranked.append((len(hits), sum(len(term) for term in hits), row["parent_asin"], hits))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [{"product_id": asin, "matched_terms": hits} for _, _, asin, hits in ranked[:limit]]
