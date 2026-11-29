"""Accounts, roles and region scoping.

* Passwords: PBKDF2-HMAC-SHA256, 200k iterations, per-user salt (stdlib only).
* Tokens: HMAC-SHA256 signed, expiring (a minimal JWT equivalent, no extra dependency).
* Scope: every user belongs to a region; operators edit only their region's
  incidents. "Break-glass" gives one incident from another region, with a
  written reason that is audited and alerts the owning region's supervisor.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

from fastapi import Depends, Header, HTTPException, Query

from mdi.ops import store

ROLES = {
    "operator": {"edit_own_region", "ack_alerts", "view_own_region"},
    "supervisor": {"edit_own_region", "ack_alerts", "view_own_region", "confirm_cancellation", "override"},
    "admin": {"edit_any_region", "ack_alerts", "view_all", "manage_users", "override", "confirm_cancellation"},
    "liaison": {"view_all"},  # Navy, ports, fisheries: read-only
    "auditor": {"view_all", "read_audit"},
}
TOKEN_TTL_S = 12 * 3600  # one watch plus handover
SEED_FILE = store.ROOT / "data/seed_users.json"


def _secret() -> bytes:
    if env := os.environ.get("MDI_SECRET"):
        return env.encode()
    p = store.ROOT / "data/.secret"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(secrets.token_hex(32))
    return p.read_text().strip().encode()


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    return salt, hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000).hex()


def create_user(username: str, password: str, name: str, role: str, region: str) -> None:
    if role not in ROLES:
        raise ValueError(f"unknown role {role}")
    salt, h = hash_password(password)
    store.execute("INSERT OR REPLACE INTO users VALUES (?,?,?,?,?,?)", (username, name, role, region, salt, h))


def seed_users() -> int:
    """Create the demo accounts listed in data/seed_users.json (demo only, never production)."""
    if not SEED_FILE.exists() or store.rows("SELECT 1 FROM users LIMIT 1"):
        return 0
    users = json.loads(SEED_FILE.read_text(encoding="utf-8"))["users"]
    for u in users:
        create_user(u["username"], u["password"], u["name"], u["role"], u["region"])
    return len(users)


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def issue_token(user: dict) -> str:
    body = _b64(json.dumps({"sub": user["username"], "role": user["role"], "region": user["region"],
                            "exp": time.time() + TOKEN_TTL_S}).encode())
    return body + "." + _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())


def read_token(token: str) -> dict:
    try:
        body, sig = token.split(".")
        good = hmac.compare_digest(_b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest()), sig)
        claims = json.loads(_unb64(body))
    except Exception as e:
        raise HTTPException(401, "invalid token") from e
    if not good or claims["exp"] < time.time():
        raise HTTPException(401, "session expired: sign in again")
    return claims


def login(username: str, password: str) -> dict:
    found = store.rows("SELECT * FROM users WHERE username = ?", (username,))
    if not found:
        hash_password(password)  # same work either way: no user-enumeration timing signal
        raise HTTPException(401, "wrong username or password")
    u = found[0]
    if not hmac.compare_digest(hash_password(password, u["salt"])[1], u["pw_hash"]):
        store.audit(username, "login_failed")
        raise HTTPException(401, "wrong username or password")
    store.audit(username, "login")
    return {"token": issue_token(u), "user": public(u)}


def public(u: dict) -> dict:
    return {"username": u.get("username") or u.get("sub"), "name": u.get("name"), "role": u["role"],
            "region": u["region"], "permissions": sorted(ROLES[u["role"]])}


def current_user(authorization: str | None = Header(None), token: str | None = Query(None)) -> dict:
    """FastAPI dependency: Bearer header, or ?token= for WebSockets and audio tags."""
    raw = (authorization or "").removeprefix("Bearer ").strip() or token
    if not raw:
        raise HTTPException(401, "sign in required")
    c = read_token(raw)
    u = store.rows("SELECT username, name, role, region FROM users WHERE username = ?", (c["sub"],))
    if not u:
        raise HTTPException(401, "account no longer exists")
    return u[0]


def can(user: dict, permission: str) -> bool:
    return permission in ROLES[user["role"]]


def require(permission: str):
    def dep(user: dict = Depends(current_user)) -> dict:
        if not can(user, permission):
            raise HTTPException(403, f"your role ({user['role']}) cannot do this")
        return user
    return dep


def require_any(*permissions: str):
    def dep(user: dict = Depends(current_user)) -> dict:
        if not any(can(user, p) for p in permissions):
            raise HTTPException(403, f"your role ({user['role']}) cannot do this")
        return user
    return dep


def can_view(user: dict, region: str, incident_id: str | None = None) -> bool:
    if can(user, "view_all") or user["region"] == region:
        return True
    return bool(incident_id and store.rows("SELECT 1 FROM grants WHERE username=? AND incident_id=?",
                                           (user["username"], incident_id)))


def can_edit(user: dict, region: str, incident_id: str | None = None) -> bool:
    if can(user, "edit_any_region"):
        return True
    if not can(user, "edit_own_region"):
        return False
    return user["region"] == region or can_view(user, "__none__", incident_id)
