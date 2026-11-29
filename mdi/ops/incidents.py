"""Incident lifecycle: create/update from an extraction report, zone it, link AIS, alert, audit."""

from __future__ import annotations

import json
import time
import uuid

from mdi.ops import alerts, store, zones
from mdi.ops.ais import fleet

STATUSES = ["open", "assigned", "on_scene", "cancellation_requested", "closed"]


def _row_to_incident(r: dict) -> dict:
    d = json.loads(r["data"] or "{}")
    return {**{k: r[k] for k in ("id", "created", "updated", "region", "zone", "status", "severity", "vessel",
                                 "lat", "lon", "created_by")}, **d}


def upsert(report: dict, transcript: str, user: str, incident_id: str | None = None, source: str = "console",
           raise_alerts: bool = True) -> dict:
    """Store the latest snapshot of an incident and fire the alert rules."""
    now = time.time()
    f = report.get("fields", {})
    pos = (f.get("position") or {}).get("value")
    lat, lon = (pos["lat"], pos["lon"]) if pos else (None, None)
    loc = zones.locate(lat, lon) if pos else {"zone": None, "region": None, "neighbours": [], "flags": []}
    vessel = (f.get("vessel_name") or {}).get("value")
    mmsi = (f.get("mmsi") or {}).get("value")
    sev_level = {"LOW": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4}.get(report.get("severity"))
    status = "cancellation_requested" if report.get("call_status") == "cancellation_requested" else "open"
    iid = incident_id or "INC-" + time.strftime("%y%m%d") + "-" + uuid.uuid4().hex[:4].upper()
    existing = store.rows("SELECT * FROM incidents WHERE id=?", (iid,))
    region = loc.get("region") or (existing[0]["region"] if existing else None) or "hq"
    data = {"report": report, "transcript": transcript, "location": loc, "source": source}
    if existing:
        prev = _row_to_incident(existing[0])
        if prev["status"] in ("assigned", "on_scene", "closed") and status == "open":
            status = prev["status"]  # do not reopen an assigned case on a re-extraction
        store.execute("UPDATE incidents SET updated=?, region=?, zone=?, status=?, severity=?, vessel=?, lat=?, lon=?, data=? "
                      "WHERE id=?", (now, region, loc.get("zone"), status, sev_level, vessel, lat, lon, json.dumps(data), iid))
    else:
        store.execute("INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      (iid, now, now, region, loc.get("zone"), status, sev_level, vessel, lat, lon, json.dumps(data), user))
    store.audit(user, "incident_update" if existing else "incident_create", iid,
                {"severity": report.get("severity"), "vessel": vessel, "zone": loc.get("zone"), "source": source})
    taker = store.rows("SELECT region FROM users WHERE username=?", (user,))
    if not existing and taker and taker[0]["region"] not in (region, "hq"):
        # The call reached another MRCC: the receiving station keeps access, the owning region takes over.
        store.execute("INSERT OR REPLACE INTO grants VALUES (?,?,?,?)", (user, iid, "received the call", now))
        alerts.raise_alert("URGENT", "handover", f"Call received by {taker[0]['region']} for your region: "
                           f"{vessel or 'unknown vessel'} in {loc.get('zone')}", iid, [region, taker[0]["region"]])
    link = fleet().link_incident(iid, vessel, mmsi, lat, lon) if (vessel or mmsi or pos) else None
    inc = get(iid)
    inc["ais_link"] = link
    if raise_alerts:  # the MRCC that received the call keeps getting this incident's alerts
        receivers = [r["region"] for r in store.rows(
            "SELECT u.region FROM grants g JOIN users u ON u.username = g.username WHERE g.incident_id=? AND g.reason=?",
            (iid, "received the call"))]
        inc["alerts"] = alerts.evaluate(inc, report, loc, receivers)
    regions = [r for r in [region] + [n["region"] for n in loc.get("neighbours", [])] if r]
    alerts.hub.send_soon({"type": "incident", "incident": _brief(inc), "regions": regions})
    return inc


def _brief(inc: dict) -> dict:
    return {k: inc.get(k) for k in ("id", "region", "zone", "status", "severity", "vessel", "lat", "lon", "updated")}


def get(iid: str) -> dict | None:
    r = store.rows("SELECT * FROM incidents WHERE id=?", (iid,))
    return _row_to_incident(r[0]) if r else None


def list_for(user: dict, include_closed: bool = False) -> list[dict]:
    q = "SELECT * FROM incidents"
    rows = store.rows(q + ("" if include_closed else " WHERE status != 'closed'") + " ORDER BY severity DESC, updated DESC")
    from mdi.ops.auth import can_view

    return [_brief(_row_to_incident(r)) for r in rows if can_view(user, r["region"], r["id"])]


def edit_field(iid: str, field: str, value, user: str) -> dict:
    """Operator correction: the original value is kept, the edit is audited and marked verified."""
    inc = get(iid)
    rep = inc["report"]
    old = rep["fields"].get(field, {})
    rep["fields"][field] = {"value": value, "confidence": 1.0, "evidence": old.get("evidence"),
                            "edited_by": user, "original": old.get("value"), "state": "verified"}
    store.audit(user, "edit_field", iid, {"field": field, "from": old.get("value"), "to": value})
    return upsert(rep, inc["transcript"], user, iid, source="operator_edit", raise_alerts=False)


def set_status(iid: str, status: str, user: str, note: str = "") -> dict:
    if status not in STATUSES:
        raise ValueError(status)
    store.execute("UPDATE incidents SET status=?, updated=? WHERE id=?", (status, time.time(), iid))
    store.audit(user, "status", iid, {"status": status, "note": note})
    inc = get(iid)
    alerts.hub.send_soon({"type": "incident", "incident": _brief(inc), "regions": [inc["region"]]})
    return inc


def break_glass(iid: str, user: dict, reason: str) -> dict:
    inc = get(iid)
    store.execute("INSERT OR REPLACE INTO grants VALUES (?,?,?,?)", (user["username"], iid, reason, time.time()))
    store.audit(user["username"], "break_glass", iid, {"reason": reason, "from_region": user["region"]})
    alerts.raise_alert("WARNING", "break_glass", f"{user['name']} ({user['region']}) opened {iid}: {reason}",
                       iid, [inc["region"]])
    return inc
