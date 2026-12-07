"""Index order JSONL byte offsets by owner and order ID without duplicating order records."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


ORDER_INDEX = Path('work/indexes/orders_v1.sqlite')
DEFAULT_ORDERS = Path('data/processed/commerce_history_v1/orders.jsonl')
VERSION = 1


class OrderIndexMismatch(OSError):
    pass


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build(orders_path: Path, output: Path):
    orders_path = Path(orders_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.order-index-') as directory:
        temporary = Path(directory) / output.name
        with closing(sqlite3.connect(temporary)) as db, db:
            db.executescript(f"""
                PRAGMA user_version = {VERSION};
                CREATE TABLE sources (sha256 TEXT NOT NULL);
                CREATE TABLE orders (
                    order_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    ordered_at TEXT NOT NULL,
                    delivered_at TEXT,
                    offset INTEGER NOT NULL,
                    size INTEGER NOT NULL
                ) WITHOUT ROWID;
                CREATE INDEX orders_user_ordered ON orders(user_id, ordered_at);
                CREATE INDEX orders_user_order ON orders(user_id, order_id);
                CREATE INDEX orders_user_status ON orders(user_id, status);
            """)
            file_hash = sha256()
            with orders_path.open('rb') as stream:
                def rows():
                    offset = 0
                    for line in stream:
                        file_hash.update(line)
                        if line.strip():
                            row = json.loads(line)
                            yield (
                                row['order_id'],
                                row['user_id'],
                                row['status'],
                                row['ordered_at'],
                                row.get('delivered_at'),
                                offset,
                                len(line),
                            )
                        offset += len(line)

                db.executemany('INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)', rows())
            db.execute('INSERT INTO sources VALUES (?)', (file_hash.hexdigest(),))
        os.link(temporary, output)


class OrderIndex:
    def __init__(self, database: Path, source_sha256: str):
        self.path = Path(database).resolve()
        try:
            with closing(self._open()) as db:
                version, = db.execute('PRAGMA user_version').fetchone()
                rows = db.execute('SELECT sha256 FROM sources').fetchall()
                db.execute('SELECT order_id, user_id, status, ordered_at, delivered_at, offset, size FROM orders LIMIT 0')
        except sqlite3.Error as error:
            raise OrderIndexMismatch('Order index could not be read') from error
        if version != VERSION or len(rows) != 1 or rows[0][0] != source_sha256:
            raise OrderIndexMismatch('Order index names a different orders file')

    def _open(self):
        return sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)

    @staticmethod
    def _read_rows(orders_path: Path, locations, *, expected_user: str):
        if not locations:
            return []
        results = []
        with orders_path.open('rb') as stream:
            size_on_disk = os.fstat(stream.fileno()).st_size
            for offset, size in sorted(locations):
                if offset < 0 or size < 1 or offset + size > size_on_disk:
                    raise OrderIndexMismatch('Order index offset leaves the source file')
                stream.seek(offset)
                try:
                    row = json.loads(stream.read(size))
                except (ValueError, UnicodeError) as error:
                    raise OrderIndexMismatch('Order index offset does not identify an order row') from error
                if row.get('user_id') != expected_user:
                    raise OrderIndexMismatch('Indexed order owner does not match')
                results.append(row)
        return results

    def get_order(self, orders_path: Path, user_id: str, order_id: str) -> dict | None:
        with closing(self._open()) as db:
            row = db.execute(
                'SELECT offset, size FROM orders WHERE order_id = ? AND user_id = ?',
                (order_id, user_id),
            ).fetchone()
        if row is None:
            return None
        loaded = self._read_rows(orders_path, [tuple(row)], expected_user=user_id)[0]
        if loaded.get('order_id') != order_id:
            raise OrderIndexMismatch('Indexed order ID does not match')
        return loaded

    def list_user_orders(self, orders_path: Path, user_id: str, *, statuses=()) -> list[dict]:
        query = 'SELECT offset, size FROM orders WHERE user_id = ?'
        params: list = [user_id]
        if statuses:
            ordered_statuses = tuple(statuses)
            placeholders = ','.join('?' for _ in ordered_statuses)
            query += f' AND status IN ({placeholders})'
            params.extend(ordered_statuses)
        with closing(self._open()) as db:
            locations = db.execute(query, params).fetchall()
        return self._read_rows(orders_path, locations, expected_user=user_id)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orders', type=Path, default=DEFAULT_ORDERS)
    parser.add_argument('--output', type=Path, default=ORDER_INDEX)
    args = parser.parse_args()
    if not args.orders.is_file():
        parser.error(f'Orders file not found: {args.orders}')
    build(args.orders, args.output)
    print(json.dumps({'orders': str(args.orders), 'output': str(args.output), 'sha256': _file_sha256(args.orders)}))
