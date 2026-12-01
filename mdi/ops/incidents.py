"""Incident lifecycle: create/update from an extraction report, zone it, link AIS, alert, audit."""

from __future__ import annotations

import difflib
import json
import time
import uuid

from mdi.ops import alerts, store, zones
from mdi.data.spoken import haversine_nm
from mdi.ops.ais import fleet

STATUSES = ["open", "hold", "assigned", "on_scene", "cancellation_requested", "closed"]
MERGE_RADIUS_NM = 5.0
MERGE_WINDOW_S = 2 * 3600  # a vessel calling again within 2 h is the same incident
MERGE_POSITION_ONLY_S = 30 * 60  # an unnamed call at the same spot within 30 min is too
HOAX_CHECK_NM = 20.0


def _same_name(a, b) -> bool:
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.85


def find_duplicate(vessel, mmsi, lat, lon, now: float | None = None) -> dict | None:
    """Record linkage for repeat calls: MMSI exact, else fuzzy vessel name (unless far apart),
    else an unnamed call within MERGE_RADIUS_NM and MERGE_POSITION_ONLY_S."""
    now = now or time.time()
    for r in store.rows("SELECT * FROM incidents WHERE status != 'closed' AND updated > ? ORDER BY updated DESC",
                        (now - MERGE_WINDOW_S,)):
        inc = _row_to_incident(r)
        their_mmsi = ((inc.get("report") or {}).get("fields", {}).get("mmsi") or {}).get("value")
        both = lat is not None and inc["lat"] is not None
        d = haversine_nm(lat, lon, inc["lat"], inc["lon"]) if both else None
        if mmsi and their_mmsi and mmsi == their_mmsi:
            return inc
        if _same_name(vessel, inc["vessel"]) and not (d is not None and d > 60):
            return inc
        if d is not None and d <= MERGE_RADIUS_NM and not (vessel and inc["vessel"]) and now - inc["updated"] <= MERGE_POSITION_ONLY_S:
            return inc
    return None


def _merge_reports(old: dict, new: dict) -> dict:
    """Field-level merge: the newer call wins; fields it did not repeat are kept from the earlier one."""
    merged = dict(new)
    fields = dict((old or {}).get("fields", {}))
    fields.update(new.get("fields", {}))
    merged["fields"] = fields
    merged["missing_fields"] = [m for m in new.get("missing_fields", []) if m not in fields]
    rank = {"LOW": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4}
    if rank.get(old.get("severity"), 0) > rank.get(new.get("severity"), 0) and new.get("call_status") != "cancellation_requested":
        merged["severity"] = old["severity"]  # a repeat call never lowers severity
    merged["safety_notes"] = list(new.get("safety_notes", [])) + ["repeat call merged into this incident"]
    return merged


def _row_to_incident(r: dict) -> dict:
    d = json.loads(r["data"] or "{}")
    return {**{k: r[k] for k in ("id", "created", "updated", "region", "zone", "status", "severity", "vessel",
                                 "lat", "lon", "created_by")}, **d}


def upsert(report: dict, transcript: str, user: str, incident_id: str | None = None, source: str = "console",
           raise_alerts: bool = True, extra: dict | None = None) -> dict:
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
    merged_from_repeat = False
    if incident_id is None and source != "operator_edit":
        dup = find_duplicate(vessel, mmsi, lat, lon, now)
        if dup:
            incident_id, merged_from_repeat = dup["id"], True
            report = _merge_reports(dup.get("report") or {}, report)
            transcript = (dup.get("transcript") or "") + "\n--- repeat call ---\n" + transcript
            f = report["fields"]
            pos = (f.get("position") or {}).get("value")
            lat, lon = (pos["lat"], pos["lon"]) if pos else (None, None)
            loc = zones.locate(lat, lon) if pos else loc
            vessel = (f.get("vessel_name") or {}).get("value")
            sev_level = {"LOW": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4}.get(report.get("severity"))
    iid = incident_id or "INC-" + time.strftime("%y%m%d") + "-" + uuid.uuid4().hex[:4].upper()
    existing = store.rows("SELECT * FROM incidents WHERE id=?", (iid,))
    region = loc.get("region") or (existing[0]["region"] if existing else None) or "hq"
    prev_calls = (_row_to_incident(existing[0]).get("calls") or 1) if existing else 0
    extra = extra or {}
    data = {"report": report, "transcript": transcript, "location": loc, "source": source,
            "calls": prev_calls + 1 if merged_from_repeat or not existing else prev_calls, **extra}
    if existing:
        prev = _row_to_incident(existing[0])
        for keep in ("plan", "search"):  # computed by the planner, not by extraction: survive re-extraction
            if prev.get(keep) is not None:
                data[keep] = prev[keep]
        if prev["status"] in ("hold", "assigned", "on_scene", "closed") and status == "open":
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
    if merged_from_repeat:
        alerts.raise_alert("INFO", "repeat_call", f"Repeat call from {vessel or 'the same position'} merged into {iid}",
                           iid, [region])
    if pos and not existing:  # plausibility: is anything actually out there?
        if not fleet().near(lat, lon, HOAX_CHECK_NM) and not fleet().has_track(vessel, mmsi):
            report.setdefault("warnings", []).append(
                f"no AIS traffic within {HOAX_CHECK_NM:.0f} nm and no matching AIS track: verify by call-back "
                "(small boats often carry no AIS, so this is not proof of a hoax)")
            data["report"] = report
            store.execute("UPDATE incidents SET data=? WHERE id=?", (json.dumps(data), iid))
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


def handover_summary(user: dict) -> dict:
    """Shift handover: what the next watch must know, in one view."""
    from mdi.ops.auth import can_view

    rows = [_row_to_incident(r) for r in store.rows("SELECT * FROM incidents WHERE status != 'closed' ORDER BY severity DESC")]
    rows = [r for r in rows if can_view(user, r["region"], r["id"])]
    open_alerts = alerts.open_alerts(None if user["region"] == "hq" else user["region"])
    out = []
    for r in rows:
        rp = r.get("report") or {}
        out.append({"id": r["id"], "vessel": r["vessel"], "severity": r["severity"], "status": r["status"], "zone": r["zone"],
                    "pob": (rp.get("fields", {}).get("pob") or {}).get("value"), "calls": r.get("calls", 1),
                    "missing": rp.get("missing_fields", []), "age_min": round((time.time() - r["created"]) / 60)})
    store.audit(user["username"], "handover_summary", "", {"incidents": len(out), "open_alerts": len(open_alerts)})
    return {"generated": time.time(), "by": user["username"], "region": user["region"], "incidents": out,
            "open_alerts": open_alerts,
            "counts": {"open": len(out), "critical": sum(1 for r in out if r["severity"] == 4),
                       "awaiting_ack": len(open_alerts),
                       "cancellation_pending": sum(1 for r in out if r["status"] == "cancellation_requested")}}


# --- two-step watch handover --------------------------------------------------------

def start_handover(user: dict, note: str = "") -> dict:
    """Step 1, outgoing officer: freeze the summary and leave a note. Until accepted the
    outgoing officer stays responsible."""
    summary = handover_summary(user)
    store.execute("UPDATE handovers SET accepted=-1 WHERE from_user=? AND accepted IS NULL", (user["username"],))
    hid = store.execute("INSERT INTO handovers (region, from_user, note, summary, created) VALUES (?,?,?,?,?)",
                        (user["region"], user["username"], note.strip()[:1000], json.dumps(summary), time.time()))
    store.audit(user["username"], "handover_start", str(hid), {"note": note[:200], "open": summary["counts"]["open"]})
    alerts.hub.send_soon({"type": "handover", "id": hid, "from": user["username"], "regions": [user["region"]]})
    return get_handover(hid)


def get_handover(hid: int) -> dict | None:
    r = store.rows("SELECT * FROM handovers WHERE id=?", (hid,))
    if not r:
        return None
    h = dict(r[0])
    h["summary"] = json.loads(h["summary"] or "{}")
    h["status"] = "accepted" if (h["accepted"] or 0) > 0 else "withdrawn" if h["accepted"] == -1 else "waiting"
    return h


def pending_handover(user: dict) -> dict | None:
    """The handover waiting for this officer: same region, someone else's, not yet accepted."""
    regions = (user["region"],) if user["region"] != "hq" else ("west", "east", "andaman", "hq")
    q = "SELECT id FROM handovers WHERE accepted IS NULL AND from_user != ? AND region IN (%s) ORDER BY created DESC LIMIT 1" % (
        ",".join("?" * len(regions)))
    r = store.rows(q, (user["username"], *regions))
    return get_handover(r[0]["id"]) if r else None


def accept_handover(hid: int, user: dict) -> dict:
    """Step 2, incoming officer: takes the watch. Open incidents the outgoing officer received
    stay visible to the incoming officer; open alarms are re-sent to them."""
    h = get_handover(hid)
    if h is None:
        raise KeyError(hid)
    if h["status"] != "waiting":
        raise ValueError(f"handover already {h['status']}")
    if h["from_user"] == user["username"]:
        raise PermissionError("you cannot accept your own handover")
    if user["region"] not in (h["region"], "hq"):
        raise PermissionError("this handover is for another region")
    now = time.time()
    store.execute("UPDATE handovers SET to_user=?, accepted=? WHERE id=?", (user["username"], now, hid))
    for g in store.rows("SELECT incident_id FROM grants WHERE username=?", (h["from_user"],)):
        store.execute("INSERT OR REPLACE INTO grants VALUES (?,?,?,?)", (user["username"], g["incident_id"], "watch handover", now))
    store.audit(user["username"], "handover_accept", str(hid), {"from": h["from_user"]})
    alerts.hub.send_soon({"type": "handover", "id": hid, "accepted_by": user["username"], "regions": [h["region"]]})
    return get_handover(hid)


# --- region transfer: a casualty that drifts into another MRCC's region ------------------

TRANSFER_HORIZON_H = 6.0
TRANSFER_MIN_SHARE = 0.5


def _drift_shares(inc: dict) -> tuple[dict[str, float], int]:
    """Share of the TRANSFER_HORIZON_H drift forecast that lies in each region."""
    from mdi.response import engine

    try:
        from mdi.api import conditions
        cond = conditions(round(inc["lat"], 2), round(inc["lon"], 2))
    except Exception:
        cond = {"wind_kn": 15.0, "wind_from_deg": 240.0, "current_kn": 0.6, "current_to_deg": 60.0}
    pts = engine.drift_particles(inc["lat"], inc["lon"], TRANSFER_HORIZON_H, cond, None, 0.5, n=300, seed=3)
    counts: dict[str, int] = {}
    for lat, lon in pts:
        z = next((z for z in zones.ZONES if zones._contains(z[3], lon, lat)), None)
        if z:
            counts[z[1]] = counts.get(z[1], 0) + 1
    return {r: n / len(pts) for r, n in counts.items()}, len(pts)


def drift_region_check(iid: str) -> dict | None:
    """Project the drift TRANSFER_HORIZON_H hours ahead; if most of it lies in another
    MRCC's region, propose handing the case over to that MRCC (once per target)."""
    inc = get(iid)
    if inc is None or inc["lat"] is None or inc["status"] == "closed":
        return None
    shares, _ = _drift_shares(inc)
    if not shares:
        return None
    region, share = max(shares.items(), key=lambda kv: kv[1])
    if region == inc["region"] or share < TRANSFER_MIN_SHARE:
        return None
    return propose_transfer(iid, region, f"drifting into {zones.REGIONS.get(region, region)}'s region: "
                                         f"{share:.0%} of the {TRANSFER_HORIZON_H:.0f} h drift forecast lies there", "system")


NEARBY_NM = 150.0


def transfer_options(iid: str) -> list[dict]:
    """Every other MRCC region, nearest first: distance from the casualty to that region's
    closest zone, and how much of the 6 h drift forecast ends up there."""
    inc = get(iid)
    if inc is None:
        return []
    lat, lon = inc["lat"], inc["lon"]
    shares = _drift_shares(inc)[0] if lat is not None else {}
    out = []
    for region, name in zones.REGIONS.items():
        if region == inc["region"]:
            continue
        best = None
        if lat is not None:
            for z in zones.ZONES:
                if z[1] != region:
                    continue
                d = 0.0 if zones._contains(z[3], lon, lat) else zones._boundary_dist_nm(z[3], lon, lat)
                if best is None or d < best[0]:
                    best = (d, z[0], z[2])
        share = round(shares.get(region, 0.0), 2)
        out.append({"region": region, "name": name,
                    "distance_nm": round(best[0]) if best else None,
                    "zone": best[1] if best else None, "centre": best[2] if best else None,
                    "drift_share": share,
                    "nearby": bool(best and best[0] <= NEARBY_NM) or share > 0})
    out.sort(key=lambda o: (not o["nearby"], -o["drift_share"], o["distance_nm"] if o["distance_nm"] is not None else 1e9))
    return out


def propose_transfer(iid: str, to_region: str, reason: str, by_user: str) -> dict | None:
    inc = get(iid)
    if inc is None or to_region == inc["region"] or to_region not in zones.REGIONS:
        return None
    open_t = store.rows("SELECT * FROM transfers WHERE incident_id=? AND status='proposed'", (iid,))
    if open_t:
        return dict(open_t[0])
    tid = store.execute("INSERT INTO transfers (incident_id, from_region, to_region, reason, created, by_user) VALUES (?,?,?,?,?,?)",
                        (iid, inc["region"], to_region, reason, time.time(), by_user))
    for u in store.rows("SELECT username FROM users WHERE region=?", (to_region,)):  # receiver can review the case first
        store.execute("INSERT OR REPLACE INTO grants VALUES (?,?,?,?)", (u["username"], iid, "transfer review", time.time()))
    store.audit(by_user, "transfer_propose", iid, {"to": to_region, "reason": reason})
    alerts.raise_alert("URGENT", "transfer", f"Hand over {inc['vessel'] or iid} to {zones.REGIONS[to_region]}? {reason}",
                       iid, [inc["region"], to_region])
    alerts.hub.send_soon({"type": "transfer", "incident_id": iid, "transfer_id": tid, "regions": [inc["region"], to_region]})
    return dict(store.rows("SELECT * FROM transfers WHERE id=?", (tid,))[0])


def decide_transfer(tid: int, user: dict, accept: bool) -> dict:
    """The receiving MRCC accepts (case changes owner; the old MRCC keeps visibility) or declines."""
    r = store.rows("SELECT * FROM transfers WHERE id=?", (tid,))
    if not r:
        raise KeyError(tid)
    t = dict(r[0])
    if t["status"] != "proposed":
        raise ValueError(f"transfer already {t['status']}")
    if user["region"] not in (t["to_region"], "hq"):
        raise PermissionError(f"only {zones.REGIONS.get(t['to_region'], t['to_region'])} can accept this case")
    now = time.time()
    store.execute("UPDATE transfers SET status=?, decided_by=?, decided=? WHERE id=?",
                  ("accepted" if accept else "declined", user["username"], now, tid))
    if accept:
        store.execute("UPDATE incidents SET region=?, updated=? WHERE id=?", (t["to_region"], now, t["incident_id"]))
        for u in store.rows("SELECT username FROM users WHERE region=?", (t["from_region"],)):  # previous owner keeps watching
            store.execute("INSERT OR REPLACE INTO grants VALUES (?,?,?,?)", (u["username"], t["incident_id"], "previous owner", now))
        for a in store.rows("SELECT id FROM alerts WHERE incident_id=? AND rule='transfer' AND acked_by IS NULL", (t["incident_id"],)):
            alerts.acknowledge(a["id"], user["username"])
    store.audit(user["username"], "transfer_accept" if accept else "transfer_decline", t["incident_id"],
                {"from": t["from_region"], "to": t["to_region"]})
    alerts.hub.send_soon({"type": "transfer", "incident_id": t["incident_id"], "transfer_id": tid,
                          "status": "accepted" if accept else "declined", "regions": [t["from_region"], t["to_region"]]})
    return dict(store.rows("SELECT * FROM transfers WHERE id=?", (tid,))[0])


def transfers_for(user: dict) -> list[dict]:
    q = "SELECT * FROM transfers WHERE status='proposed'"
    rows = [dict(r) for r in store.rows(q + " ORDER BY created DESC")]
    out = []
    for r in rows:
        if user["region"] == "hq" or user["region"] in (r["from_region"], r["to_region"]):
            inc = get(r["incident_id"]) or {}
            r.update(vessel=inc.get("vessel"), severity=inc.get("severity"),
                     from_name=zones.REGIONS.get(r["from_region"], r["from_region"]), to_name=zones.REGIONS.get(r["to_region"], r["to_region"]))
            out.append(r)
    return out
