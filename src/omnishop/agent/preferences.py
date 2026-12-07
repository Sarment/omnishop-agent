"""Explicit, owner-bound shopping budget preferences for the local host."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from omnishop.runtime.step_store import owner_hash


PREFERENCE_SCHEMA = 'domain-usd-budget-v1'


class PreferenceConflict(ValueError):
    """An edit was based on a superseded state."""


def validate_domain(domain):
    if not isinstance(domain, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}', domain):
        raise ValueError('Use an exact catalog source domain')
    return domain


class PreferenceStore:
    def __init__(self, path, *, clock=None):
        self.path = Path(path).resolve()
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def _connect(self, mode):
        return sqlite3.connect(self.path.as_uri() + f'?mode={mode}', uri=True)

    def _now(self):
        now = self.clock()
        if now.utcoffset() is None:
            raise ValueError('Preference clock must be timezone aware')
        return now.astimezone(timezone.utc)

    def inspect(self, owner, domain):
        key = owner_hash(owner), validate_domain(domain)
        with closing(self._connect('ro')) as db:
            row = db.execute('''SELECT budget_minor, revision, updated_at, expires_at
                FROM shopping_budget_preferences WHERE owner=? AND domain=?''', key).fetchone()
        if row is None:
            return None
        budget, revision, updated, expires = row
        if type(budget) is not int or not 0 < budget <= 100_000_000:
            raise ValueError('Stored USD budget is invalid')
        if not isinstance(revision, str) or not re.fullmatch('[a-f0-9]{32}', revision):
            raise ValueError('Stored preference revision is invalid')
        start, end = datetime.fromisoformat(updated), datetime.fromisoformat(expires)
        if start.utcoffset() is None or end.utcoffset() is None or end <= start:
            raise ValueError('Stored preference lifetime is invalid')
        now = self._now()
        return {'domain': domain, 'budget_minor': budget, 'currency': 'USD',
                'revision': revision, 'updated_at': updated, 'expires_at': expires,
                'active': start <= now < end,
                'source': 'explicit_local_owner_setting'}

    def set_budget(self, owner, domain, budget_minor, *, ttl_days=90, expected_revision=None):
        key = owner_hash(owner), validate_domain(domain)
        if type(budget_minor) is not int or not 0 < budget_minor <= 100_000_000:
            raise ValueError('Budget must be between 1 and 100000000 USD cents')
        if type(ttl_days) is not int or not 1 <= ttl_days <= 365:
            raise ValueError('Preference lifetime must be between 1 and 365 days')
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        with closing(self._connect('rw')) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('''CREATE TABLE IF NOT EXISTS shopping_budget_preferences (
                owner TEXT NOT NULL, domain TEXT NOT NULL, budget_minor INTEGER NOT NULL,
                revision TEXT NOT NULL, updated_at TEXT NOT NULL, expires_at TEXT NOT NULL,
                PRIMARY KEY(owner, domain))''')
            row = db.execute('SELECT revision FROM shopping_budget_preferences WHERE owner=? AND domain=?', key).fetchone()
            if (row[0] if row else None) != expected_revision:
                raise PreferenceConflict('Preference changed. Inspect the current revision before editing.')
            now = self._now()
            revision = uuid4().hex
            db.execute('''INSERT INTO shopping_budget_preferences VALUES (?,?,?,?,?,?)
                ON CONFLICT(owner, domain) DO UPDATE SET budget_minor=excluded.budget_minor,
                revision=excluded.revision, updated_at=excluded.updated_at, expires_at=excluded.expires_at''',
                       (*key, budget_minor, revision, now.isoformat(), (now + timedelta(days=ttl_days)).isoformat()))
        return revision

    def revoke(self, owner, domain, *, expected_revision):
        key = owner_hash(owner), validate_domain(domain)
        with closing(self._connect('rw')) as db, db:
            changed = db.execute('DELETE FROM shopping_budget_preferences WHERE owner=? AND domain=? AND revision=?',
                                 (*key, expected_revision)).rowcount
            if changed != 1:
                raise PreferenceConflict('Preference changed. Inspect the current revision before revoking.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--demo-user', required=True, help='Trusted local synthetic account')
    parser.add_argument('--domain', required=True)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('inspect')
    save = actions.add_parser('set-budget')
    save.add_argument('--budget-minor', type=int, required=True)
    save.add_argument('--ttl-days', type=int, default=90)
    save.add_argument('--expected-revision', help='Required when replacing an existing preference')
    revoke = actions.add_parser('revoke')
    revoke.add_argument('--expected-revision', required=True)
    args = parser.parse_args()
    store = PreferenceStore(args.database)
    key = args.demo_user, args.domain
    try:
        if args.action == 'inspect':
            result = store.inspect(*key)
        elif args.action == 'set-budget':
            revision = store.set_budget(*key, args.budget_minor, ttl_days=args.ttl_days,
                                        expected_revision=args.expected_revision)
            result = {'status': 'saved', 'revision': revision}
        else:
            store.revoke(*key, expected_revision=args.expected_revision)
            result = {'status': 'revoked'}
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f'Preference operation refused: {error}\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
