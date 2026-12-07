"""Index catalog JSONL byte offsets without duplicating product data."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


CATALOG_ASIN_INDEX = Path('work/indexes/catalog_asin_v1.sqlite')
CATALOG_SHARDS = Path('data/processed/scale_100x_v1_2_1/products')
VERSION = 1


class CatalogIndexMismatch(OSError):
    pass


def build(paths, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.catalog-asin-') as directory:
        temporary = Path(directory) / output.name
        with closing(sqlite3.connect(temporary)) as db, db:
            db.executescript(f"""
                PRAGMA user_version = {VERSION};
                CREATE TABLE sources (domain TEXT PRIMARY KEY, sha256 TEXT NOT NULL);
                CREATE TABLE positions (
                    asin TEXT NOT NULL, domain TEXT NOT NULL, offset INTEGER NOT NULL, size INTEGER NOT NULL,
                    PRIMARY KEY (asin, domain)
                ) WITHOUT ROWID;
            """)
            for path in paths:
                domain = path.stem.removeprefix('products_')
                file_hash = sha256()
                with path.open('rb') as stream:
                    def positions():
                        offset = 0
                        for line in stream:
                            file_hash.update(line)
                            if line.strip():
                                row = json.loads(line)
                                if row['source_domain'] != domain:
                                    raise CatalogIndexMismatch(f'Shard domain differs from product row: {path}')
                                yield row['parent_asin'], domain, offset, len(line)
                            offset += len(line)

                    db.executemany('INSERT OR IGNORE INTO positions VALUES (?, ?, ?, ?)', positions())
                db.execute('INSERT INTO sources VALUES (?, ?)', (domain, file_hash.hexdigest()))
        os.link(temporary, output)


class CatalogAsinIndex:
    def __init__(self, database, source_hashes):
        self.path = Path(database).resolve()
        try:
            with closing(self._open()) as db:
                version, = db.execute('PRAGMA user_version').fetchone()
                hashes = dict(db.execute('SELECT domain, sha256 FROM sources'))
                db.execute('SELECT asin, domain, offset, size FROM positions LIMIT 0')
        except sqlite3.Error as error:
            raise CatalogIndexMismatch('Catalog ASIN index could not be read') from error
        if version != VERSION or hashes != source_hashes:
            raise CatalogIndexMismatch('Catalog ASIN index names different source shards')

    def _open(self):
        return sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)

    def get(self, product_ids, paths):
        if not paths or not product_ids:
            return {}
        positions = defaultdict(list)
        with closing(self._open()) as db:
            for asin in product_ids:
                for domain, offset, size in db.execute(
                    'SELECT domain, offset, size FROM positions WHERE asin = ?', (asin,),
                ):
                    if domain in paths:
                        positions[domain].append((offset, size, asin))
        found = {}
        for domain, path in paths.items():
            if rows := positions.get(domain):
                with path.open('rb') as stream:
                    size_on_disk = os.fstat(stream.fileno()).st_size
                    for offset, size, asin in sorted(rows):
                        if asin in found:
                            continue
                        if offset < 0 or size < 1 or offset + size > size_on_disk:
                            raise CatalogIndexMismatch('Catalog ASIN index offset leaves the source shard')
                        stream.seek(offset)
                        try:
                            row = json.loads(stream.read(size))
                        except (ValueError, UnicodeError) as error:
                            raise CatalogIndexMismatch('Catalog ASIN index offset does not identify a row') from error
                        if row.get('parent_asin') != asin or row.get('source_domain') != domain:
                            raise CatalogIndexMismatch('Indexed catalog row identity does not match')
                        found[asin] = row
        return found


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG_SHARDS)
    parser.add_argument('--output', type=Path, default=CATALOG_ASIN_INDEX)
    args = parser.parse_args()
    paths = sorted(args.catalog.glob('products_*.jsonl'))
    if not paths:
        parser.error('No catalog shards were found')
    build(paths, args.output)
