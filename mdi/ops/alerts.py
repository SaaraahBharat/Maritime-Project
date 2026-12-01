"""Alert engine: rules -> levels -> push -> acknowledge -> escalate.

Levels: INFO < WARNING < URGENT < DISTRESS. DISTRESS and URGENT alerts must be
acknowledged; if nobody does within ACK_TIMEOUT_S they escalate to the
supervisor, then to the regional commander. DISTRESS is never rate-limited.
Every alert, acknowledgement and escalation is written to the audit log.
"""

from __future__ import annotations

import asyncio
import json
import time

from mdi.ops import store

LEVELS = ["INFO", "WARNING", "URGENT", "DISTRESS"]
ACK_TIMEOUT_S = [60, 180]  # supervisor after 1 min, commander after 3 min
ESCALATION_TO = ["watch officer", "supervisor", "regional commander"]
DEDUP_S = 120  # same rule + incident within this window is not re-raised (except DISTRESS)


def rules(inc: dict, report: dict, loc: dict) -> list[tuple[str, str, str]]:
    """(level, rule, message) for one incident snapshot."""
    out = []
    sev = report.get("severity")
    vessel = inc.get("vessel") or "unknown vessel"
    status = report.get("call_status")
    if status == "no_speech":
        out.append(("WARNING", "no_speech", f"Silent or empty call ({inc['id']}): call back on channel 16"))
    elif status == "cancellation_requested":
        out.append(("URGENT", "cancellation", f"{vessel} cancelled distress: supervisor must confirm before closing"))
    elif sev == "CRITICAL":
        out.append(("DISTRESS", "critical", f"CRITICAL: {vessel}, {', '.join(report['fields'].get('incident_types', {}).get('value') or [])}"))
    elif sev == "HIGH":
        out.append(("URGENT", "high", f"HIGH severity: {vessel}"))
    else:
        out.append(("INFO", "new_incident", f"New incident: {vessel} ({sev})"))
    if status == "relay":
        out.append(("URGENT", "relay", f"MAYDAY RELAY: {vessel} in distress, relayed by another station"))
    if len(report.get("parties") or []) > 1:
        out.append(("URGENT", "multi_vessel", f"{len(report['parties'])} vessels involved: plan assets for each"))
    for w in report.get("warnings") or []:
        out.append(("WARNING", "plausibility", f"{vessel}: {w}"))
    for f in loc.get("flags") or []:
        out.append(("WARNING", "zone", f"{vessel}: {f}"))
    if "position" in (report.get("missing_fields") or []) and sev in ("HIGH", "CRITICAL"):
        out.append(("URGENT", "no_position", f"{vessel}: no position yet, ask the caller first"))
    return out


class Hub:
    """WebSocket fan-out; each client sees its own region (HQ roles see all)."""

    def __init__(self) -> None:
        self.clients: dict[int, tuple[object, dict]] = {}  # id(websocket) -> (websocket, user)
        self.loop: asyncio.AbstractEventLoop | None = None  # the server's loop, for events raised in worker threads

    async def send(self, event: dict) -> None:
        msg = json.dumps(event, default=str)
        dead = []
        for key, (ws, user) in list(self.clients.items()):
            regions = event.get("regions")
            if regions and user["region"] not in regions and user["region"] != "hq":
                continue
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(key)
        for d in dead:
            self.clients.pop(d, None)

    def send_soon(self, event: dict) -> None:
        try:
            asyncio.get_running_loop().create_task(self.send(event))
        except RuntimeError:  # worker thread (asyncio.to_thread) or outside the server (tests, scripts)
            if self.loop is not None and self.loop.is_running():
                asyncio.run_coroutine_threadsafe(self.send(event), self.loop)


hub = Hub()


def raise_alert(level: str, rule: str, message: str, incident_id: str, regions: list[str]) -> dict | None:
    """One row per region concerned, so each MRCC acknowledges its own copy.

    De-duplication: the same rule for the same incident is not repeated within DEDUP_S.
    DISTRESS is exempt from the time window (a new distress always gets through) but is
    not duplicated while an identical one is still unacknowledged.
    """
    now = time.time()
    first = None
    for region in list(dict.fromkeys(regions or ["hq"])):
        if level == "DISTRESS":
            dup = store.rows("SELECT 1 FROM alerts WHERE incident_id=? AND rule=? AND region=? AND acked_by IS NULL",
                             (incident_id, rule, region))
        else:
            dup = store.rows("SELECT 1 FROM alerts WHERE incident_id=? AND rule=? AND region=? AND created>?",
                             (incident_id, rule, region, now - DEDUP_S))
        if dup:
            continue
        aid = store.execute("INSERT INTO alerts (incident_id, level, rule, message, region, created) VALUES (?,?,?,?,?,?)",
                            (incident_id, level, rule, message, region, now))
        store.audit("system", "alert", incident_id, {"level": level, "rule": rule, "message": message, "region": region})
        alert = {"id": aid, "incident_id": incident_id, "level": level, "rule": rule, "message": message,
                 "region": region, "created": now, "acked_by": None, "escalation": 0}
        hub.send_soon({"type": "alert", "alert": alert, "regions": [region]})
        first = first or alert
    return first


def evaluate(inc: dict, report: dict, loc: dict, extra_regions: list[str] | None = None) -> list[dict]:
    regions = [r for r in [loc.get("region")] + [n["region"] for n in loc.get("neighbours", [])] + (extra_regions or []) if r]
    regions = list(dict.fromkeys(regions)) or ["hq"]
    return [a for lv, rule, msg in rules(inc, report, loc) if (a := raise_alert(lv, rule, msg, inc["id"], regions))]


def acknowledge(alert_id: int, user: str) -> dict:
    store.execute("UPDATE alerts SET acked_by=?, acked_at=? WHERE id=? AND acked_by IS NULL", (user, time.time(), alert_id))
    store.audit(user, "ack_alert", str(alert_id))
    a = store.rows("SELECT * FROM alerts WHERE id=?", (alert_id,))
    if a:
        hub.send_soon({"type": "ack", "alert": a[0], "regions": [a[0]["region"]]})
    return a[0] if a else {}


def open_alerts(region: str | None = None) -> list[dict]:
    q = "SELECT * FROM alerts WHERE acked_by IS NULL AND level IN ('URGENT','DISTRESS')"
    args: tuple = ()
    if region and region != "hq":
        q += " AND region=?"
        args = (region,)
    return store.rows(q + " ORDER BY created DESC", args)


def escalate_due(now: float | None = None) -> list[dict]:
    """Escalate unacknowledged URGENT/DISTRESS alerts past their timeout (called every few seconds)."""
    now = now or time.time()
    changed = []
    for a in open_alerts():
        level = a["escalation"]
        if level < len(ACK_TIMEOUT_S) and now - a["created"] >= ACK_TIMEOUT_S[level]:
            store.execute("UPDATE alerts SET escalation=? WHERE id=?", (level + 1, a["id"]))
            store.audit("system", "escalate", str(a["id"]), {"to": ESCALATION_TO[level + 1]})
            a["escalation"] = level + 1
            changed.append(a)
            hub.send_soon({"type": "escalation", "alert": a, "to": ESCALATION_TO[level + 1], "regions": [a["region"]]})
    return changed


async def escalation_loop(period_s: float = 5.0) -> None:
    while True:
        try:
            escalate_due()
        except Exception:
            pass
        await asyncio.sleep(period_s)
