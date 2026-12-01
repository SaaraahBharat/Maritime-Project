"""Operational store: users, incidents, alerts and a tamper-evident audit log (SQLite).

SQLite keeps the demo self-contained on a laptop; the schema maps one-to-one onto
Postgres for a deployment. Every write that matters goes through `audit()`, whose
entries are hash-chained (each hash covers the previous one), so editing or
deleting a past entry is detectable with `verify_audit()`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.environ.get("MDI_DB", ROOT / "data/ops.db"))
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY, name TEXT, role TEXT, region TEXT, salt TEXT, pw_hash TEXT);
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY, created REAL, updated REAL, region TEXT, zone TEXT, status TEXT,
    severity INTEGER, vessel TEXT, lat REAL, lon REAL, data TEXT, created_by TEXT);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT, level TEXT, rule TEXT, message TEXT,
    region TEXT, created REAL, acked_by TEXT, acked_at REAL, escalation INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS grants (
    username TEXT, incident_id TEXT, reason TEXT, created REAL, PRIMARY KEY (username, incident_id));
CREATE TABLE IF NOT EXISTS handovers (
    id INTEGER PRIMARY KEY AUTOINCREMENT, region TEXT, from_user TEXT, note TEXT, summary TEXT,
    created REAL, to_user TEXT, accepted REAL);
CREATE TABLE IF NOT EXISTS transfers (
    id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT, from_region TEXT, to_region TEXT, reason TEXT,
    created REAL, by_user TEXT, status TEXT DEFAULT 'proposed', decided_by TEXT, decided REAL);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, username TEXT, action TEXT, target TEXT,
    payload TEXT, prev_hash TEXT, hash TEXT);
"""


@contextmanager
def db():
    with _lock:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(DB_PATH)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()


def init() -> None:
    with db() as con:
        con.executescript(SCHEMA)


def rows(sql: str, args: tuple = ()) -> list[dict]:
    with db() as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def execute(sql: str, args: tuple = ()) -> int:
    with db() as con:
        return con.execute(sql, args).lastrowid


# --- audit log ----------------------------------------------------------------------

def _hash(prev: str, ts: float, user: str, action: str, target: str, payload: str) -> str:
    return hashlib.sha256(f"{prev}|{ts:.6f}|{user}|{action}|{target}|{payload}".encode()).hexdigest()


def audit(user: str, action: str, target: str = "", payload: dict | None = None) -> None:
    body = json.dumps(payload or {}, sort_keys=True, default=str)
    with db() as con:
        last = con.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
        prev = last["hash"] if last else "genesis"
        ts = time.time()
        con.execute("INSERT INTO audit (ts, username, action, target, payload, prev_hash, hash) VALUES (?,?,?,?,?,?,?)",
                    (ts, user, action, target, body, prev, _hash(prev, ts, user, action, target, body)))


def verify_audit() -> dict:
    """Recompute the chain; returns the first broken entry if any."""
    prev = "genesis"
    entries = rows("SELECT * FROM audit ORDER BY id")
    for e in entries:
        if e["prev_hash"] != prev or e["hash"] != _hash(prev, e["ts"], e["username"], e["action"], e["target"], e["payload"]):
            return {"ok": False, "entries": len(entries), "broken_at": e["id"]}
        prev = e["hash"]
    return {"ok": True, "entries": len(entries)}
