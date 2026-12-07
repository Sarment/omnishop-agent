"""Observed prices for explicitly configured synthetic seller offers."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


_IDENTIFIER = re.compile(r'[a-z0-9][a-z0-9_-]{0,63}', re.ASCII)
_ASIN = re.compile(r'[A-Z0-9]{10}', re.ASCII)


def _identifier(value):
    return isinstance(value, str) and _IDENTIFIER.fullmatch(value) is not None


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError('Observed price timestamps must be ISO strings')
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() is None:
        raise ValueError('Observed price timestamps must include a timezone')
    return instant.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class Observation:
    observed_at: datetime
    price_minor: int
    evidence_ref: str

    def view(self):
        return {'observed_at': self.observed_at.isoformat(), 'price_minor': self.price_minor,
                'evidence_ref': self.evidence_ref}


class PriceHistory:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        source = json.loads(raw)
        if (not isinstance(source, dict) or source.get('schema') != 'omnishop-simulated-price-history-v1'
                or source.get('simulation') is not True or source.get('currency') != 'USD'
                or not _identifier(source.get('snapshot_id')) or not isinstance(source.get('offers'), list)):
            raise ValueError('Invalid simulated USD price history')
        self.snapshot_id = source['snapshot_id']
        self.source_sha256 = sha256(raw).hexdigest()
        offers = {}
        products = {}
        for offer in source['offers']:
            if not isinstance(offer, dict):
                raise ValueError('Invalid simulated offer')
            product, seller, variant = (offer.get(key) for key in ('product_id', 'seller_id', 'variant_id'))
            key = (product, seller, variant)
            if (not isinstance(product, str) or _ASIN.fullmatch(product) is None
                    or not _identifier(seller) or not _identifier(variant) or key in offers
                    or not isinstance(offer.get('observations'), list) or not offer['observations']):
                raise ValueError('Each offer requires a distinct product, seller and variant, and at least one observation')
            observations = {}
            for row in offer['observations']:
                if not isinstance(row, dict) or type(row.get('price_minor')) is not int or row['price_minor'] < 0:
                    raise ValueError('An observed price must be a nonnegative integer number of USD cents')
                observed, minor = _timestamp(row.get('observed_at')), row['price_minor']
                if observed in observations:
                    raise ValueError('Duplicate observed timestamp for the same offer')
                token = sha256(json.dumps([key, observed.isoformat(), minor]).encode()).hexdigest()[:24]
                observations[observed] = Observation(observed, minor, f'sim-price:{self.snapshot_id}:{token}')
            offers[key] = tuple(observations[instant] for instant in sorted(observations))
            products.setdefault(product, []).append((seller, variant, offers[key]))
        self._offers = offers
        self._products = {product: tuple(sorted(entries)) for product, entries in products.items()}

    def summary(self, context, product, *, seller_id=None, variant_id=None, start=None, end=None, series_limit=None):
        if any(value is not None and not _identifier(value) for value in (seller_id, variant_id)):
            raise ValueError('Use exact seller and variant IDs from a simulated offer')
        if series_limit is not None and (type(series_limit) is not int or not 2 <= series_limit <= 12):
            raise ValueError('The optional series limit must be an integer from 2 to 12')
        start_date, end_date = (date.fromisoformat(value) if value is not None else None for value in (start, end))
        if start_date and end_date and start_date >= end_date:
            raise ValueError('Invalid price history date range')
        offers = []
        for seller, variant, events in self._products.get(product, ()):
            if seller_id not in (None, seller) or variant_id not in (None, variant):
                continue
            observed = []
            for event in events:
                local_date = event.observed_at.astimezone(context.timezone).date()
                if (event.observed_at <= context.reference_at and (start_date is None or local_date >= start_date)
                        and (end_date is None or local_date < end_date)):
                    observed.append(event)
            if observed:
                low = min(observed, key=lambda quote: quote.price_minor)
                offer = {'seller_id': seller, 'variant_id': variant, 'observation_count': len(observed),
                         'first_observed_at': observed[0].observed_at.isoformat(),
                         'latest_observed': observed[-1].view(), 'lowest_observed': low.view()}
                if series_limit is not None:
                    indices = (range(len(observed)) if len(observed) <= series_limit else
                               (index * (len(observed) - 1) // (series_limit - 1) for index in range(series_limit)))
                    offer['observed_series'] = [observed[index].view() for index in indices]
                    offer['series_sampled'] = len(observed) > series_limit
                offers.append(offer)
        shown = offers[:5]
        return {'product_id': product, 'simulation': True, 'snapshot_id': self.snapshot_id, 'currency': 'USD',
                'as_of': context.reference_at.isoformat(), 'timezone': str(context.timezone),
                'requested_start': start, 'requested_end_exclusive': end, 'offers': shown,
                'more_offers': len(shown) < len(offers), 'coverage': 'observed_snapshots_only',
                'evidence_refs': list(dict.fromkeys(event['evidence_ref'] for offer in shown for event in
                                                    (offer['latest_observed'], offer['lowest_observed'],
                                                     *offer.get('observed_series', ()))))}

    def assess(self, context, order, line, rule, *, ordered_at):
        """Reprice against the latest eligible observation for the original offer."""
        if (not isinstance(rule, dict) or type(rule.get('window_days')) is not int
                or not 1 <= rule['window_days'] <= 366 or type(rule.get('max_quote_age_hours')) is not int
                or not 1 <= rule['max_quote_age_hours'] <= 24 * 366):
            return {'reason': 'price_protection_unavailable'}
        deadline = ordered_at + timedelta(days=rule['window_days'])
        price = {'deadline': deadline.isoformat()}
        if context.reference_at > deadline:
            return price | {'reason': 'outside_window'}
        seller, variant = line.get('seller_id'), line.get('variant_id')
        quantity, basis = line['quantity'], line.get('price_basis')
        if (not _identifier(seller) or not _identifier(variant) or order.get('currency') != 'USD'
                or not (basis == 'item_only_line_paid' or basis == 'item_only_unit_paid' and quantity == 1)):
            return price | {'reason': 'offer_or_comparable_payment_missing'}
        events = self._offers.get((line['product_id'], seller, variant), ())
        found = next((event for event in reversed(events) if ordered_at < event.observed_at <= context.reference_at), None)
        if found is None:
            return price | {'reason': 'no_matching_observed_quote'}
        if context.reference_at - found.observed_at > timedelta(hours=rule['max_quote_age_hours']):
            return price | {'reason': 'quote_stale'}
        paid = line['paid_amount_minor']
        quote_total = found.price_minor * quantity
        comparison = {'seller_id': seller, 'variant_id': variant, 'currency': 'USD',
                      'paid_unit_minor': paid // quantity if paid % quantity == 0 else None,
                      'latest_observed': found.view(), 'difference_minor': max(0, paid - quote_total)}
        if basis == 'item_only_line_paid':
            comparison.update(quantity=quantity, paid_line_minor=paid, quoted_line_minor=quote_total)
        return price | {'reason': 'eligible' if quote_total < paid else 'no_price_drop',
                        'comparison': comparison}
