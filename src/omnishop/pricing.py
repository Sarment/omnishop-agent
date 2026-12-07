"""Validation of observed catalog prices; never synthesize or round prices."""

from decimal import Decimal, localcontext


def catalog_price_minor(value):
    """Validate an observed numeric USD price without rounding or inventing it."""
    if type(value) not in (int, float):
        return None
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        return None
    with localcontext() as context:
        context.prec = max(28, len(amount.as_tuple().digits) + 2)
        minor = amount * 100
        return minor if minor == minor.to_integral_value() else None


def compare_catalog_pair(cards):
    """Compute the snapshot price gap for two distinct, observed USD listings."""
    if len(cards) != 2:
        return None
    amounts = {}
    for card in cards:
        amount = catalog_price_minor(card['price'])
        if card['currency'] != 'USD' or card['price_basis'] != 'catalog_snapshot' or amount is None:
            return None
        amounts[card['product_id']] = int(amount)
    if len(amounts) != 2:
        return None
    lower, higher = sorted(amounts, key=amounts.__getitem__)
    difference = amounts[higher] - amounts[lower]
    dollars, cents = divmod(difference, 100)
    return {
        'basis': 'catalog_snapshot', 'currency': 'USD', 'prices_minor': amounts,
        'difference_minor': difference, 'display_difference': f'${dollars:,}.{cents:02d}',
        'lower_price_product_id': lower if difference else None,
        'evidence_refs': [card['price_evidence_ref'] for card in cards],
    }


