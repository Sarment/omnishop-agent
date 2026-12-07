"""High-confidence catalog roles for query authoring and retrieval filtering."""

import re
from typing import Any


def classify(product: dict[str, Any]) -> dict[str, Any]:
    title = product.get("title") or ""
    subject = re.split(r"[,;]?\s+with\s+", title, maxsplit=1, flags=re.I)[0]
    path = " > ".join(product.get("category_path", [])).lower()
    domain = product.get("source_domain")
    product_type = "unknown"
    accessory_for = None
    confidence = "low"
    reasons = []

    checks = [
        (r"\b(?:replacement\s+)?ear\s*pads?\b|\bearpads?\b", "headphones", "headphone_earpads"),
        (r"\b(?:phone|iphone|smartphone)\s+(?:case|cover)\b|\bcase\s+for\s+(?:iphone|phone|pixel|galaxy)\b", "smartphone", "phone_case"),
        (r"\b(?:pen\s+refills?|ink\s+cartridges?|fountain\s+pen\s+refills?|bottled\s+ink)\b", "fountain_pen", "pen_refill_or_ink"),
        (r"\b(?:curtain|drapery|window)\s+rods?\b|\bwindow\s+(?:hardware|curtain\s+rod)\b", "curtains", "curtain_hardware"),
    ]
    for pattern, parent, role in checks:
        title_match = re.search(pattern, subject, re.I)
        path_match = re.search(pattern, path, re.I)
        if role == "pen_refill_or_ink":
            path_match = path.rsplit(" > ", 1)[-1] in {"pen refills", "bottled ink"}
        if title_match and path_match:
            product_type, accessory_for, confidence = role, parent, "high"
            reasons.append(f"title_and_category_match:{role}")
            break

    if product_type == "unknown" and re.search(r"\b(?:office|desk|ergonomic)\s+chairs?\b|\brolling chair for office desk\b", subject, re.I):
        product_type, confidence = "office_chair", "high"
        reasons.append("title_identifies_office_chair")
        if domain in {"All_Beauty", "Beauty_and_Personal_Care"}:
            reasons.append("title_domain_conflict")

    if product_type == "unknown" and domain == "Office_Products" and re.search(r"\bfountain\s+pen\b", title, re.I):
        product_type, confidence = "fountain_pen", "medium"
        reasons.append("title_identifies_fountain_pen")
    if product_type == "unknown" and re.search(r"\b(?:iphone|galaxy|pixel)\s+[\w+ ]+\s+(?:case|cover)\b", title, re.I):
        product_type, accessory_for, confidence = "phone_case", "smartphone", "medium"
        reasons.append("phone_model_and_case_in_title")
    if product_type == "unknown" and domain == "Electronics" and re.search(r"\bheadphones?\b|\bearbuds?\b", title, re.I):
        if re.search(r"\b(?:beanie|hat|scarf)\b", title, re.I):
            product_type, confidence = "bluetooth_wearable", "medium"
            reasons.append("title_indicates_wearable_audio")
        elif not re.search(r"\b(?:case|cover|earpads?|replacement\s+parts?)\b", subject, re.I) and re.search(r"\b(?:headset|earphones?|neckband|wireless headphones?)\b", subject, re.I):
            product_type, confidence = "headphones", "medium"
            reasons.append("title_suggests_headphones")
    if product_type == "unknown" and domain == "Home_and_Kitchen" and re.search(r"\bcurtains?\b", title, re.I):
        if re.search(r"\b(?:rod|hardware|clip\s+rings?)\b", title, re.I):
            product_type, accessory_for, confidence = "curtain_hardware", "curtains", "medium"
            reasons.append("title_suggests_curtain_hardware")
        elif re.search(r"\b(?:panels?|drapes?)\b", title, re.I):
            product_type, confidence = "curtains", "medium"
            reasons.append("title_suggests_curtain_panel")
    if product_type == "unknown" and domain == "Electronics" and re.search(r"\bheadphones?\b|\bearbuds?\b", title, re.I):
        if re.search(r"\b(?:compatible with|for)\b.*\b(?:headphones?|earbuds?)\b", title, re.I) and re.search(r"\b(?:case|cover|earpads?|replacement)\b", title, re.I):
            product_type, accessory_for, confidence = "headphone_accessory", "headphones", "medium"
            reasons.append("compatibility_phrase_indicates_headphone_accessory")

    conflict = "title_domain_conflict" in reasons
    return {
        "product_type": product_type,
        "accessory_for": accessory_for,
        "type_confidence": confidence,
        "type_conflict": conflict,
        "type_reason_codes": reasons,
        "safe_to_auto_filter_as_accessory": bool(accessory_for and confidence == "high"),
        "safe_for_anchor_generation": not conflict,
    }


def eligible_for_explicit_type(product: dict[str, Any], requested_type: str) -> bool:
    """Reject only corroborated accessories for an explicit main-product request."""
    label = classify(product)
    return not (
        label["safe_to_auto_filter_as_accessory"] and label["accessory_for"] == requested_type
    )
