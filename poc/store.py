import hashlib
import os
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine, event, insert, text

from database.tables import POC_TABLES, audit_logs, meta

DATA = Path(os.environ.get('PANCREAS_DATA', 'poc_data')).resolve()


def open_database():
    (DATA / 'files').mkdir(parents=True, exist_ok=True)
    engine = create_engine(f'sqlite:///{DATA / "poc.db"}', connect_args={'timeout': 30})
    event.listen(engine, 'connect', lambda link, _: link.execute('PRAGMA foreign_keys=ON'))
    meta.create_all(engine, tables=POC_TABLES)
    with engine.begin() as db:
        for action in ('UPDATE', 'DELETE'):
            db.execute(text(f"CREATE TRIGGER IF NOT EXISTS audit_no_{action.lower()} BEFORE {action} ON audit_logs "
                            "BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END"))
    return engine


def log(db, user_id, action, object_type=None, object_id=None, detail=None):
    db.execute(insert(audit_logs).values(user_id=user_id, action=action, object_type=object_type,
                                         object_id=object_id, detail=detail))


def lock(db):
    """Take the write lock before reading, so a version check cannot go stale."""
    if not db.connection.dbapi_connection.in_transaction:
        db.exec_driver_sql('BEGIN IMMEDIATE')


def file_hash(path):
    with open(path, 'rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def save_array(array):
    name = f'{uuid.uuid4().hex}.npy'
    np.save(DATA / 'files' / name, np.asfortranarray(array))
    return name, file_hash(DATA / 'files' / name)


def save_mask(mask):
    return save_array(np.packbits(mask.ravel(order='F') > 0))


@lru_cache(maxsize=8)
def open_array(name):
    return np.load(DATA / 'files' / name, mmap_mode='r')


@lru_cache(maxsize=12)
def open_mask(name, shape):
    bits = np.unpackbits(np.load(DATA / 'files' / name), count=int(np.prod(shape)))
    mask = bits.reshape(shape, order='F')
    mask.flags.writeable = False
    return mask
