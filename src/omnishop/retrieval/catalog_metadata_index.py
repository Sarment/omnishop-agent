"""SQLite metadata prefilter index for frozen catalog shards."""

import argparse
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from omnishop.pricing import catalog_price_minor


CATALOG_METADATA_INDEX = Path('work/indexes/catalog_metadata_v1.sqlite')
CATALOG_SHARDS = Path('data/processed/scale_100x_v1_2_1/products')
VERSION = 2


class CatalogMetadataIndexMismatch(OSError):
    pass


def _normalize_category_label(value: str) -> str:
    return ' '.join(str(value).casefold().split())


def _category_tokens(path) -> str:
    if not path:
        return ''
    return '|' + '|'.join(_normalize_category_label(label) for label in path) + '|'


@lru_cache(maxsize=256)
def _phrase_pattern(phrase):
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"(?!\w)"
    return re.compile(pattern, re.I)


def _phrase_in(phrase, text):
    return _phrase_pattern(phrase).search(text) is not None


def _exact_category_suffix(path, suffix):
    if not suffix:
        return True
    return len(path) >= len(suffix) and all(
        left.casefold() == right.casefold() for left, right in zip(path[-len(suffix):], suffix, strict=True)
    )


def build(paths, output: Path):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.catalog-meta-') as directory:
        temporary = Path(directory) / output.name
        with closing(sqlite3.connect(temporary)) as db, db:
            db.executescript(f"""
                PRAGMA user_version = {VERSION};
                CREATE TABLE sources (domain TEXT PRIMARY KEY, sha256 TEXT NOT NULL);
                CREATE TABLE items (
                    asin TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    retrieval_qa INTEGER NOT NULL,
                    budget_recommendation INTEGER NOT NULL,
                    catalog_scope TEXT NOT NULL,
                    currency TEXT,
                    price_minor INTEGER,
                    price_valid INTEGER NOT NULL,
                    leaf_category TEXT,
                    category_tokens TEXT NOT NULL,
                    category_path_json TEXT NOT NULL,
                    PRIMARY KEY (asin, domain)
                ) WITHOUT ROWID;
                CREATE INDEX items_domain_budget
                    ON items(domain, retrieval_qa, budget_recommendation, catalog_scope, currency, price_minor);
                CREATE INDEX items_domain_leaf
                    ON items(domain, retrieval_qa, catalog_scope, price_valid, leaf_category, price_minor);
            """)
            for path in paths:
                path = Path(path)
                domain = path.stem.removeprefix('products_')
                file_hash = sha256()
                with path.open('rb') as stream:
                    def rows():
                        for line in stream:
                            file_hash.update(line)
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            if row['source_domain'] != domain:
                                raise CatalogMetadataIndexMismatch(f'Shard domain differs from product row: {path}')
                            eligibility = row.get('eligibility')
                            if not isinstance(eligibility, dict):
                                eligibility = {}
                            price = row.get('price')
                            minor = catalog_price_minor(price)
                            minor_int = int(minor) if minor is not None else None
                            if minor_int is not None and minor_int.bit_length() >= 63:
                                minor_int = None
                            price_valid = 1 if (price is None or minor_int is not None) else 0
                            cat_path = row.get('category_path', [])
                            leaf_cat = _normalize_category_label(cat_path[-1]) if cat_path else None
                            yield (
                                row['parent_asin'],
                                domain,
                                1 if eligibility.get('retrieval_qa') is True else 0,
                                1 if eligibility.get('budget_recommendation') is True else 0,
                                row.get('catalog_scope', 'primary_catalog'),
                                row.get('currency'),
                                minor_int,
                                price_valid,
                                leaf_cat,
                                _category_tokens(cat_path),
                                json.dumps(cat_path, ensure_ascii=False),
                            )

                    db.executemany('INSERT OR IGNORE INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', rows())
                db.execute('INSERT INTO sources VALUES (?, ?)', (domain, file_hash.hexdigest()))
        os.link(temporary, output)


class CatalogMetadataIndex:
    def __init__(self, database: Path, source_hashes: dict[str, str]):
        self.path = Path(database).resolve()
        try:
            with closing(self._open()) as db:
                version, = db.execute('PRAGMA user_version').fetchone()
                hashes = dict(db.execute('SELECT domain, sha256 FROM sources'))
                db.execute(
                    'SELECT asin, domain, retrieval_qa, budget_recommendation, catalog_scope, '
                    'currency, price_minor, price_valid, leaf_category, category_tokens, category_path_json '
                    'FROM items LIMIT 0'
                )
        except sqlite3.Error as error:
            raise CatalogMetadataIndexMismatch('Catalog metadata index could not be read') from error
        if version != VERSION or hashes != source_hashes:
            raise CatalogMetadataIndexMismatch('Catalog metadata index names different source shards')

    def _open(self):
        return sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)

    def allowed_product_ids(
        self,
        domain: str,
        exclusions: dict[str, str],
        *,
        category: str | None = None,
        category_path=None,
        budget_minor: int | None = None,
        budget_inclusive: bool = False,
    ) -> set[str]:
        clauses = [
            "domain = ?",
            "retrieval_qa = 1",
            "catalog_scope = 'primary_catalog'",
            "price_valid = 1",
        ]
        params: list = [domain]
        if budget_minor is not None:
            op = '<=' if budget_inclusive else '<'
            clauses.append(
                f"budget_recommendation = 1 AND currency = 'USD' AND price_minor IS NOT NULL AND price_minor {op} ?"
            )
            params.append(budget_minor)
        if category:
            norm_cat = _normalize_category_label(category)
            if norm_cat:
                clauses.append("instr(category_tokens, ?) > 0")
                params.append(norm_cat)
        if category_path:
            suffix_tokens = '|' + '|'.join(_normalize_category_label(label) for label in category_path) + '|'
            clauses.append("instr(category_tokens, ?) > 0")
            params.append(suffix_tokens)
        select_cols = 'asin, category_path_json' if (category or category_path) else 'asin'
        sql = f"SELECT {select_cols} FROM items WHERE {' AND '.join(clauses)}"
        allowed = set()
        with closing(self._open()) as db:
            for row in db.execute(sql, params):
                asin = row[0]
                if exclusions.get(asin) == domain:
                    continue
                if category or category_path:
                    path = json.loads(row[1])
                    if category and not any(_phrase_in(category, label) for label in path):
                        continue
                    if category_path and not _exact_category_suffix(path, category_path):
                        continue
                allowed.add(asin)
        return allowed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG_SHARDS)
    parser.add_argument('--output', type=Path, default=CATALOG_METADATA_INDEX)
    args = parser.parse_args()
    paths = sorted(args.catalog.glob('products_*.jsonl'))
    if not paths:
        parser.error('No catalog shards were found')
    build(paths, args.output)
    print(json.dumps({'shards': len(paths), 'output': str(args.output)}))
