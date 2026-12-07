"""Read first-listing events and account-scoped follows in the synthetic store snapshot."""

from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


def catalog_store_id(domain):
    return f'sim-store-{domain.lower()}'


def instant(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError('Store timestamps need a timezone')
    return timestamp.astimezone(timezone.utc)


class StoreArrivals:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        source = json.loads(raw)
        if source.get('schema') != 'omnishop-simulated-stores-v1' or source.get('simulation') is not True:
            raise ValueError('Expected an explicitly simulated store snapshot')
        self.source_sha256 = sha256(raw).hexdigest()
        self.reference_at = instant(source['reference_at'])
        self.stores, self._names, self._events, self._follows = {}, {}, {}, {}
        for row in source['stores']:
            domain, name = row['source_domain'], row['name']
            key = row['store_id']
            if (not re.fullmatch(r'[A-Za-z0-9_]+', domain) or key != catalog_store_id(domain)
                    or key in self.stores or not name.strip() or name.casefold() in self._names):
                raise ValueError('Invalid store identity in snapshot')
            self.stores[key] = {'store_id': key, 'name': name, 'source_domain': domain}
            self._names[name.casefold()] = key
            self._events[key] = []
        seen = set()
        for row in source['listings']:
            store, product = row['store_id'], row['product_id']
            if store not in self.stores or not re.fullmatch(r'[A-Z0-9]{10}', product) or (store, product) in seen:
                raise ValueError('Invalid or duplicate first listing event')
            seen.add((store, product))
            when = instant(row['first_listed_at'])
            self._events[store].append((when, product))
        for row in source['follows']:
            owner, store = row['user_id'], row['store_id']
            when = instant(row['followed_at'])
            owned = self._follows.setdefault(owner, {})
            if not owner.strip() or store not in self.stores or store in owned:
                raise ValueError('Invalid or duplicate follow relationship')
            owned[store] = when
        self.stats = {'stores': len(self.stores), 'listing_events': len(seen),
                      'follow_relationships': sum(len(rows) for rows in self._follows.values())}

    def list_store(self, context, store, **options):
        key = store.strip().casefold()
        store_id = key if key in self.stores else self._names.get(key) or self._names.get(f'{key} demo store')
        return self._arrivals(context, [store_id] if store_id else [], **options)

    def list_followed(self, context, **options):
        context.require_follow_reads()
        as_of = min(context.reference_at, self.reference_at)
        stores = [key for key, followed_at in self._follows.get(context.user_id, {}).items() if followed_at <= as_of]
        # The owner is bound into the scope reference but never supplied by the model.
        return self._arrivals(context, stores, owner=context.user_id, **options)

    def _arrivals(self, context, stores, *, owner=None, start=None, end=None, limit=3):
        if type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError('A limit from one through five is required')
        as_of = min(context.reference_at, self.reference_at)
        end_date = date.fromisoformat(end) if end else as_of.astimezone(context.timezone).date() + timedelta(days=1)
        start_date = date.fromisoformat(start) if start else end_date - timedelta(days=7)
        if start_date >= end_date:
            raise ValueError('Invalid listing date range')
        selected = []
        for key in stores:
            for when, product in self._events[key]:
                if when <= as_of and start_date <= when.astimezone(context.timezone).date() < end_date:
                    selected.append((when, key, product))
        selected.sort(key=lambda entry: (-entry[0].timestamp(), entry[1], entry[2]))
        scope_digest = sha256(json.dumps([self.source_sha256, owner, sorted(stores), start_date.isoformat(),
                                          end_date.isoformat(), as_of.isoformat(), str(context.timezone)]).encode()).hexdigest()[:24]
        scope_ref = f'follows:{scope_digest}' if owner is not None else f'store-scope:{scope_digest}'
        items = [{'product_id': product, 'store_id': key, 'source_domain': self.stores[key]['source_domain'],
                  'first_listed_at': when.isoformat(), 'evidence_ref': f'store-listing:{key}:{product}'}
                 for when, key, product in selected[:limit]]
        return {'simulation': True, 'as_of': as_of.isoformat(), 'timezone': str(context.timezone),
                'start': start_date.isoformat(), 'end_exclusive': end_date.isoformat(),
                'stores': [self.stores[key] for key in sorted(stores)], 'total_matches': len(selected),
                'listings': items, 'more_matches': len(selected) > len(items),
                'evidence_refs': [scope_ref, *(row['evidence_ref'] for row in items)]}
