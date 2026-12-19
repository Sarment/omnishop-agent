"""Lightweight Chinese-to-English query expansion for English catalog and knowledge retrieval."""

from __future__ import annotations

import re

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_ZH_TO_EN_LEXICON: tuple[tuple[str, str], ...] = (
    # Knowledge & buying guides
    ("订阅", "subscription box"),
    ("礼盒", "subscription box"),
    ("自动续费", "renewal"),
    ("续费", "renewal"),
    ("取消", "cancel"),
    ("退款", "refund"),
    ("退钱", "refund"),
    ("跳过", "skip pause"),
    ("暂停", "skip pause"),
    ("发货", "shipment"),
    ("期数", "shipment"),
    ("灯泡", "light bulb"),
    ("流明", "lumens"),
    ("瓦数", "wattage power"),
    ("功率", "wattage power"),
    ("纯银", "sterling silver"),
    ("镀银", "silver plating"),
    ("窗帘", "curtain"),
    ("遮光", "blackout"),
    ("隔热", "thermal insulated"),
    ("电子书", "ebook"),
    ("延保", "warranty"),
    ("保修", "warranty"),
    ("关税", "customs duty"),
    ("海关", "customs duty"),
    # Product specifications, materials, mounting & sizing
    ("材质", "material cotton nylon rubber silicone steel plastic"),
    ("材料", "material cotton nylon rubber silicone steel plastic"),
    ("尺寸", "size dimensions diameter fit"),
    ("大小", "size dimensions diameter fit"),
    ("线径", "size dimensions diameter fit"),
    ("规格", "size dimensions diameter fit"),
    ("件数", "pack count pieces set"),
    ("套装", "pack count pieces set"),
    ("安装", "mount mounting install"),
    ("固定", "mount mounting install"),
    ("粘性", "adhesive mount screw"),
    ("粘胶", "adhesive mount screw"),
    ("背胶", "adhesive mount screw"),
    ("螺丝", "screw"),
    ("防水", "waterproof leakproof"),
    ("防漏", "waterproof leakproof"),
    ("耐咬", "chew teething puppy durable"),
    ("磨牙", "chew teething puppy durable"),
    ("幼犬", "chew teething puppy durable"),
    ("电池", "battery charging rechargeable"),
    ("充电", "battery charging rechargeable"),
    ("续航", "battery charging rechargeable"),
    ("亮度", "brightness dimming color temperature"),
    ("调光", "brightness dimming color temperature"),
    ("色温", "brightness dimming color temperature"),
    ("重量", "weight capacity lbs"),
    ("承重", "weight capacity lbs"),
)


def has_cjk(text: str) -> bool:
    """Return True if text contains any CJK unified ideograph."""
    return bool(text and _CJK_RE.search(text))


def expand_bilingual_query(query: str) -> str:
    """Append curated English keywords when a query contains Chinese characters."""
    if not has_cjk(query):
        return query
    en_terms: list[str] = []
    seen: set[str] = set()
    for zh_pat, en_phrase in _ZH_TO_EN_LEXICON:
        if zh_pat in query:
            for token in en_phrase.split():
                if token not in seen:
                    seen.add(token)
                    en_terms.append(token)
    if not en_terms:
        return query
    return f"{query} {' '.join(en_terms)}"
