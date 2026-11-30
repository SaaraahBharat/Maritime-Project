"""Response planner: from an extracted incident to a concrete plan the controller approves.

For each incident type the plan names the roles needed (hoist rescue, fast boat,
fire-fighting ship, tow, medical evacuation), sizes them to the persons on board,
picks the fastest free asset for each role, adds ships of opportunity to alert,
the search area from the drift model, and what to tell the caller. The controller
only approves (Send), parks (Hold) or closes (Resolved); nothing is dispatched
without that click.
"""

from __future__ import annotations

import math

from mdi.data.spoken import haversine_nm

# role -> (asset kinds in order of preference, people carried per unit)
ROLES = {
    "helicopter rescue": (["helicopter"], 10),
    "fast rescue boat": (["boat"], 15),
    "fire-fighting ship": (["ship"], 120),
    "patrol ship": (["ship"], 120),
    "tow / escort boat": (["boat", "ship"], 15),
    "medical evacuation": (["helicopter", "boat"], 2),
}
# incident type -> (roles, life-threatening?, what to tell the caller)
RULES = {
    "capsizing": (["helicopter rescue", "fast rescue boat", "patrol ship"], True,
                  "Everyone into life jackets now; stay together with the boat; fire a flare when you hear us."),
    "man_overboard": (["helicopter rescue", "fast rescue boat"], True,
                      "Keep the person in sight, throw a life ring, mark the position, do not jump in."),
    "fire": (["fire-fighting ship", "fast rescue boat"], True,
             "Close doors and vents to the fire, life jackets on, prepare to abandon to the life raft."),
    "flooding": (["patrol ship", "fast rescue boat"], True,
                 "Start all pumps, find and plug the leak, life jackets on."),
    "collision": (["patrol ship", "fast rescue boat", "helicopter rescue"], True,
                  "Check for injuries and flooding, stay close to the other vessel, life jackets on."),
    "medical": (["medical evacuation"], False,
                "Keep the patient still and warm; a doctor will advise on this channel."),
    "engine_failure": (["tow / escort boat"], False,
                       "Drop anchor if the depth allows, show lights, report position every 30 minutes."),
    "grounding": (["tow / escort boat", "patrol ship"], False,
                  "Do not try to refloat; check the hull for leaks; life jackets on."),
}
HELI_MAX_WIND_KN = 45.0
SEV_NAME = {1: "LOW", 2: "MODERATE", 3: "HIGH", 4: "CRITICAL"}


def _eta_min(asset, lat: float, lon: float) -> float:
    return haversine_nm(asset.lat, asset.lon, lat, lon) / asset.speed_kn * 60


def plan(report: dict, lat: float | None, lon: float | None, assets: list, busy: set[str],
         conditions: dict | None = None, nearby_vessels: list[dict] | None = None,
         search: dict | None = None) -> dict:
    f = report.get("fields", {})
    types = (f.get("incident_types") or {}).get("value") or []
    pob = (f.get("pob") or {}).get("value")
    vessel = (f.get("vessel_name") or {}).get("value") or "Unknown vessel"
    sev = report.get("severity") or "UNKNOWN"
    status = report.get("call_status")

    if status == "cancellation_requested":
        return {"kind": "cancelled", "headline": f"{vessel} cancelled the distress call",
                "advice": "Confirm with the vessel that everyone is safe before resolving.", "units": [], "alert_ships": []}
    if lat is None:
        return {"kind": "need_position", "headline": f"{vessel}: position not heard yet",
                "advice": "Ask the caller for their position, or for a landmark and distance.", "units": [], "alert_ships": []}

    roles: list[str] = []
    life = sev in ("HIGH", "CRITICAL")
    advice = []
    for t in types:
        r, threat, say = RULES.get(t, ([], False, ""))
        life = life or threat
        roles += [x for x in r if x not in roles]
        if say:
            advice.append(say)
    if not roles:
        roles = ["fast rescue boat"] if life else ["tow / escort boat"]

    wind = (conditions or {}).get("wind_kn", 0) or 0
    notes = []
    if wind > HELI_MAX_WIND_KN and any("helicopter" in ROLES[r][0] for r in roles):
        notes.append(f"Wind {wind:.0f} kn is above the helicopter limit: surface units only")

    # Size life-saving roles to the people at risk.
    people = pob or (8 if life else 4)
    units, used = [], set(busy)
    for role in roles:
        kinds, capacity = ROLES[role]
        if wind > HELI_MAX_WIND_KN:
            kinds = [k for k in kinds if k != "helicopter"] or ["boat"]
        need = 1
        if role in ("helicopter rescue", "fast rescue boat") and life and people:
            need = min(3, max(1, math.ceil(people / capacity / (2 if len(roles) > 1 else 1))))
        cands = sorted((a for a in assets if a.kind in kinds and a.name not in used), key=lambda a: _eta_min(a, lat, lon))
        for a in cands[:need]:
            used.add(a.name)
            units.append({"asset": a.name, "kind": a.kind, "role": role, "eta_min": round(_eta_min(a, lat, lon)),
                          "distance_nm": round(haversine_nm(a.lat, a.lon, lat, lon), 1), "from": [a.lat, a.lon]})
    units.sort(key=lambda u: u["eta_min"])

    ships = [v for v in (nearby_vessels or []) if v["distance_nm"] <= 20][:3]
    if life and ships:
        advice.append("Ask nearby ships to divert and keep a lookout.")
    what = ", ".join(t.replace("_", " ") for t in types) or "distress"
    headline = f"{vessel} · {what}" + (f" · {pob} people" if pob else "")
    first = units[0]["eta_min"] if units else None
    sar = sar_action_plan(report, types, life, lat, lon, units, ships if life else [], search, conditions, pob)
    return {
        "sar": sar,
        "kind": "rescue" if life else "assist",
        "priority": sev,
        "headline": headline,
        "units": units,
        "alert_ships": [{"name": v["name"], "mmsi": v["mmsi"], "distance_nm": v["distance_nm"], "eta_min": v["eta_min"]}
                        for v in (ships if life else [])],
        "search": search,
        "advice": " ".join(dict.fromkeys(advice)) or "Keep the vessel on channel 16 and report every 15 minutes.",
        "notes": notes,
        "first_help_min": first,
        "summary": (f"Send {len(units)} unit{'s' if len(units) != 1 else ''}" + (f", first on scene in {first} min" if first else "")
                    + (f", alert {len(ships)} nearby ship{'s' if len(ships) != 1 else ''}" if life and ships else "")),
    }


# --- IAMSAR-style SAR action plan -----------------------------------------------------
# Simplified from the IAMSAR Manual (Vol. II, mission coordination): emergency phase, SAR
# mission coordinator (SMC), on-scene coordinator (OSC), datum and search area, per-unit
# tasking with search pattern and track spacing, communications, notifications, SITREPs.

PATTERNS = {  # (pattern, when it is used)
    "sector": ("Sector search (VS)", "person in the water, accurate datum"),
    "square": ("Expanding square search (SS)", "small area, position known within narrow limits"),
    "parallel": ("Parallel track search (PS)", "larger area, several units"),
}
TRACK_SPACING_NM = {"person": {"helicopter": 0.3, "boat": 0.2, "ship": 0.5},
                    "craft": {"helicopter": 1.0, "boat": 0.5, "ship": 1.5}}


def _phase(sev: str, life: bool) -> str:
    if life or sev in ("HIGH", "CRITICAL"):
        return "DISTRESS phase (DETRESFA)"
    if sev == "MODERATE":
        return "ALERT phase (ALERFA)"
    return "UNCERTAINTY phase (INCERFA)"


def _nearest_port(lat: float, lon: float) -> str:
    from mdi.data import gazetteer as gz

    lm = min(gz.LANDMARKS, key=lambda l: haversine_nm(lat, lon, l.lat, l.lon))
    return lm.name.replace(" lighthouse", "").replace(" Prongs Reef", "")


def sar_action_plan(report: dict, types: list[str], life: bool, lat: float, lon: float, units: list[dict],
                    ships: list[dict], search: dict | None, conditions: dict | None, pob) -> dict:
    from mdi.ops import zones

    sev = report.get("severity") or "UNKNOWN"
    loc = zones.locate(lat, lon)
    smc = loc.get("mrcc") or "MRCC Mumbai"
    port = _nearest_port(lat, lon)
    target = "person" if ({"man_overboard", "capsizing", "collision"} & set(types)) else "craft"
    searching = life and target == "person" or "capsizing" in types
    datum = search or {"lat": lat, "lon": lon, "r90_nm": 1.0, "drift_nm": 0.0}

    taskings = []
    for i, u in enumerate(units):
        kind = u["kind"]
        if searching:
            pat = "sector" if (kind == "helicopter" and target == "person") else ("square" if kind == "boat" else "parallel")
            name, why = PATTERNS[pat]
            ts = TRACK_SPACING_NM[target].get(kind, 0.5)
            task = (f"{name} from the datum, track spacing {ts} nm, "
                    f"{'first leg into the wind' if kind == 'helicopter' else 'first leg down-drift'}")
        elif "fire" in types and kind == "ship":
            task = "Proceed to the casualty, fire-fighting and boundary cooling, prepare to take off crew"
        elif "medical" in types and kind in ("helicopter", "boat"):
            task = f"Medical evacuation: hoist or transfer the patient, land at {port}, ambulance on standby"
        elif {"engine_failure", "grounding"} & set(types):
            task = f"Proceed to the casualty, take in tow or escort to {port}"
        else:
            task = "Proceed to the casualty at best speed, assist and report on arrival"
        taskings.append({"unit": u["asset"], "kind": kind, "role": u["role"], "eta_min": u["eta_min"],
                         "task": task, "csp": [round(datum["lat"], 4), round(datum["lon"], 4)]})

    osc = next((u["asset"] for u in units if u["kind"] == "ship"), None) or (units[0]["asset"] if units else None)
    if ships and (not units or ships[0]["eta_min"] < units[0]["eta_min"]):
        osc_note = f"{ships[0]['name']} (nearest ship) acts as OSC until {osc or 'the first SAR unit'} arrives"
    else:
        osc_note = f"{osc} on arrival" if osc else "first unit on scene"

    notify = [f"{n['mrcc']} (neighbouring zone, {n['distance_nm']} nm from the border)" for n in loc.get("neighbours", [])]
    notify.append("Coast Guard Regional HQ (SAR operations)")
    if life:
        notify += ["Indian Navy Maritime Operations Centre (additional units on request)",
                   "NAVAREA VIII coordinator: MAYDAY RELAY / navigational warning to shipping within 50 nm"]
    if any(w in (report.get("fields", {}).get("vessel_type") or {}).get("value", "") or "" for w in ("fishing", "trawler")) \
            or "fishing" in (report.get("fields", {}).get("vessel_name", {}) or {}).get("evidence", "").lower():
        notify.append("State Fisheries Department and fishing harbour (crew list, families)")
    if "medical" in types or "fire" in types or life:
        notify.append(f"Hospital and ambulance at {port} (landing point for casualties)")
    if "medical" in types:
        notify.append("TMAS telemedical advice to the vessel on the working channel")
    if loc.get("imbl_nm") is not None and loc["imbl_nm"] <= 5:
        notify.append("MRCC Colombo (casualty near the maritime boundary)")

    from mdi.ops.languages import expected, name

    langs = [name(c) for c in expected(loc.get("zone"))]
    if langs:
        notify.append(f"Interpreter on the working channel if needed: {', '.join(langs)} (usual languages in {loc['zone']})")
    wind = (conditions or {}).get("wind_kn")
    constraints = []
    if wind is not None:
        constraints.append(f"Wind {wind:.0f} kn" + (", above helicopter limit: surface units only" if wind > HELI_MAX_WIND_KN else ""))
    if pob:
        constraints.append(f"{pob} persons to recover; rescue capacity planned: "
                           f"{sum(ROLES[u['role']][1] for u in units)}")

    return {
        "phase": _phase(sev, life),
        "smc": f"{smc} (SAR Mission Coordinator)",
        "osc": osc_note,
        "datum": {"lat": round(datum["lat"], 4), "lon": round(datum["lon"], 4), "drift_nm": datum.get("drift_nm", 0),
                  "search_radius_nm": datum.get("r90_nm"), "basis": "reported position drifted 1 h with wind and current; 90% radius"},
        "taskings": taskings,
        "comms": ["Distress and calling: VHF Ch 16 / 2182 kHz", "On-scene working: VHF Ch 67 (SAR)",
                  "Aircraft on scene: 123.1 MHz; emergency 121.5 MHz", "SITREPs to Regional HQ by landline / INMARSAT-C"],
        "notify": notify,
        "medical": ("Treat for hypothermia and near-drowning; casualties landed at " + port) if target == "person" and life
                   else ("Burns and smoke inhalation care; casualties landed at " + port) if "fire" in types
                   else ("Cardiac care advice by TMAS; patient landed at " + port) if "medical" in types else None,
        "constraints": constraints,
        "sitrep": "SITREP 1 within 15 minutes of tasking, then every hour and on any major change",
        "termination": ("Continue until every person is accounted for; suspension only by the SMC after a full search "
                        "of the probable area" if life else "Close when the vessel is safe in port or no longer needs help"),
    }
