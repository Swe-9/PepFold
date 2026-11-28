"""Accounts for PepFold: sign up / sign in with salted PBKDF2 passwords and opaque session cookies.

Storage (local JSON files, no external service):
  web/users.json     {user_id: {email, name, salt, pw_hash, created}}
  web/sessions.json  {token: {user_id, created, expires}}

Passwords are never stored: PBKDF2-HMAC-SHA256, 200k iterations, 16-byte random salt per user. Session tokens
are 32-byte random URL-safe strings set as an HttpOnly, SameSite=Lax cookie ("mf_session", 14 days).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
USERS = os.path.join(HERE, "users.json")
SESSIONS = os.path.join(HERE, "sessions.json")
COOKIE = "mf_session"
SESSION_DAYS = 14
_lock = threading.Lock()
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def public(user: dict, uid: str) -> dict:
    return {"id": uid, "email": user["email"], "name": user.get("name") or user["email"].split("@")[0]}


def signup(email: str, password: str, name: str = "") -> tuple[str, dict]:
    email = email.strip().lower()
    if not EMAIL_RE.match(email):
        raise ValueError("Enter a valid email address.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    with _lock:
        users = _load(USERS)
        if any(u["email"] == email for u in users.values()):
            raise ValueError("An account with this email already exists. Sign in instead.")
        uid = secrets.token_hex(8)
        salt = secrets.token_bytes(16)
        users[uid] = {"email": email, "name": name.strip()[:60], "salt": salt.hex(), "pw_hash": _hash(password, salt),
                      "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        _save(USERS, users)
    return uid, users[uid]


def login(email: str, password: str) -> tuple[str, dict]:
    email = email.strip().lower()
    users = _load(USERS)
    for uid, u in users.items():
        if u.get("demo"):
            continue  # demo accounts sign in only through the demo buttons
        if u["email"] == email:
            if hmac.compare_digest(u["pw_hash"], _hash(password, bytes.fromhex(u["salt"]))):
                return uid, u
            break
    raise ValueError("Incorrect email or password.")


def new_session(uid: str) -> str:
    token = secrets.token_urlsafe(32)
    with _lock:
        sess = _load(SESSIONS)
        now = time.time()
        sess = {k: v for k, v in sess.items() if v["expires"] > now}  # drop expired
        sess[token] = {"user_id": uid, "created": now, "expires": now + SESSION_DAYS * 86400}
        _save(SESSIONS, sess)
    return token


def end_session(token: str | None):
    if not token:
        return
    with _lock:
        sess = _load(SESSIONS)
        if sess.pop(token, None) is not None:
            _save(SESSIONS, sess)


def user_for(token: str | None) -> tuple[str, dict] | None:
    if not token:
        return None
    s = _load(SESSIONS).get(token)
    if not s or s["expires"] < time.time():
        return None
    u = _load(USERS).get(s["user_id"])
    return (s["user_id"], u) if u else None
