import hashlib
import secrets
from datetime import timedelta

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import HTTPException
from sqlalchemy import delete, insert, select, update

from database.tables import now, user_sessions, users
from poc.store import log

IDLE, LOCK, REFRESH = timedelta(minutes=15), timedelta(minutes=15), timedelta(seconds=20)
MAX_FAILED, MIN_PASSWORD = 5, 12
hasher = PasswordHasher()
DUMMY = hasher.hash(secrets.token_hex(16))


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def add_user(db, username, password, role):
    if len(password) < MIN_PASSWORD:
        raise ValueError('Use at least 12 characters.')
    return db.execute(insert(users).values(username=username, password_hash=hasher.hash(password),
                                           role=role)).inserted_primary_key[0]


def password_ok(saved, password):
    try:
        return hasher.verify(saved, password)
    except VerifyMismatchError:
        return False


def login(db, username, password):
    """Return a session token, or None. The caller must commit either way, so failures are counted."""
    user = db.execute(select(users).where(users.c.username == username)).first()
    locked = user and user.locked_until and user.locked_until > now()
    correct = password_ok(user.password_hash if user else DUMMY, password)
    if not user or locked or not correct:
        if user and not locked:
            failed = user.failed_logins + 1
            full = failed >= MAX_FAILED
            db.execute(update(users).where(users.c.id == user.id).values(
                failed_logins=0 if full else failed, locked_until=now() + LOCK if full else None))
        log(db, user.id if user else None, 'login_failed')
        return None
    token = secrets.token_urlsafe(32)
    db.execute(update(users).where(users.c.id == user.id).values(failed_logins=0, locked_until=None))
    db.execute(insert(user_sessions).values(user_id=user.id, token_hash=token_hash(token), last_seen=now()))
    log(db, user.id, 'login')
    return token


def current_user(db, token):
    row = db.execute(select(user_sessions.c.id.label('session_id'), user_sessions.c.last_seen, users)
                     .join(users).where(user_sessions.c.token_hash == token_hash(token or ''))).first()
    if row and now() - row.last_seen <= IDLE:
        if now() - row.last_seen > REFRESH:
            db.execute(update(user_sessions).where(user_sessions.c.id == row.session_id).values(last_seen=now()))
        return row
    if row:
        db.execute(delete(user_sessions).where(user_sessions.c.id == row.session_id))
    raise HTTPException(401, 'Please log in.')


def approval_type(user):
    return 'Clinician-approved' if user.verified_clinical else 'Simulated approval – test account'
