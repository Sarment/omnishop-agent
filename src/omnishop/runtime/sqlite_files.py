"""Local storage housekeeping for private SQLite databases."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3


def create_private_database(path):
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return
    os.close(descriptor)


def finish_local_delete(path):
    """Describe local page cleanup after the caller commits a secure-delete transaction."""
    path = Path(path).resolve()
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=0)) as db:
            mode, = db.execute('PRAGMA journal_mode').fetchone()
            if mode == 'wal':
                busy, frames, checkpointed = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
                if busy:
                    return 'wal_checkpoint_pending'
                return 'wal_truncated' if (frames, checkpointed) == (0, 0) else 'not_verified'
            journal = path.with_name(path.name + '-journal')
            return 'rollback_journal_present' if journal.exists() else 'main_database'
    except sqlite3.Error:
        return 'not_verified'
