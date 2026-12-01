"""Live traffic picture (radar view): AIS vessel positions, tracks and status.

The default source is a seeded simulator so the console works offline: ~150
vessels on realistic courses and speeds (speed distributions from real AIS when
data/external/ais/speed_by_type.json exists), with 6 h of track history. A real
feed (aisstream.io, Coast Guard AIS, satellite AIS) only has to call
`Fleet.ingest(mmsi, lat, lon, sog, cog, ts, **static)`.

Derived signals:
* AIS dark: a vessel at sea that stopped reporting for longer than DARK_AFTER_S;
* vessels near an incident: BallTree (haversine) nearest neighbours + ETA;
* distress link: a call's vessel name / MMSI matched to a live track.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from mdi.data import gazetteer as gz
from mdi.data.spoken import destination, haversine_nm
from mdi.ops import zones

DARK_AFTER_S = 30 * 60
TRACK_STEP_S = 180
HISTORY_S = 6 * 3600
FLAGS = [("India", "419", 0.55), ("Panama", "351", 0.1), ("Liberia", "636", 0.1), ("Marshall Is.", "538", 0.08),
         ("Singapore", "563", 0.08), ("Sri Lanka", "417", 0.04), ("UAE", "470", 0.05)]
TYPES = {  # type: (share, median kn, sd kn, typical length m)
    "fishing": (0.42, 3.2, 1.5, 18), "cargo": (0.22, 11.7, 2.5, 180), "tanker": (0.12, 11.7, 2.0, 230),
    "passenger": (0.05, 14.0, 3.0, 120), "tug": (0.06, 8.0, 2.0, 30), "pleasure": (0.05, 6.0, 2.0, 14),
    "dhow": (0.08, 6.5, 1.5, 25),
}
PORTS = ["Mumbai", "Kochi", "Chennai", "Visakhapatnam", "Kolkata", "Mundra", "Kandla", "Tuticorin", "Port Blair",
         "Colombo", "Singapore", "Jebel Ali", "Salalah", "Mangalore", "Paradip", "Goa"]


@dataclass
class Vessel:
    mmsi: str
    name: str
    vtype: str
    flag: str
    length_m: int
    destination: str
    lat: float
    lon: float
    sog: float  # speed over ground, kn
    cog: float  # course over ground, deg
    status: str = "underway"  # underway | fishing | anchored | in_distress | rescue_asset
    last_seen: float = 0.0
    reporting: bool = True
    track: list[tuple[float, float, float]] = field(default_factory=list)  # (ts, lat, lon)
    incident_id: str | None = None

    def summary(self, now: float) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "track"}
        d["age_s"] = round(now - self.last_seen)
        d["dark"] = self.is_dark(now)
        d["zone"] = zones.locate(self.lat, self.lon)["zone"]
        return d

    def is_dark(self, now: float) -> bool:
        return self.status not in ("anchored",) and now - self.last_seen > DARK_AFTER_S


def _in_sea(lat: float, lon: float) -> bool:
    return any(zones._contains(z[3], lon, lat) for z in zones.ZONES) and not _near_coast_land(lat, lon)


_LM = [(lm.lat, lm.lon, math.cos(math.radians(lm.lat))) for lm in gz.LANDMARKS]


def _near_coast_land(lat: float, lon: float) -> bool:
    """Cheap land guard: within 4 nm of a gazetteer landmark counts as coast (equirectangular)."""
    return any(((lat - a) * 60) ** 2 + ((lon - b) * 60 * k) ** 2 < 16 for a, b, k in _LM)


class Fleet:
    def __init__(self, n: int = 150, seed: int = 11) -> None:
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.vessels: dict[str, Vessel] = {}
        self.t = time.time() - HISTORY_S
        self._speeds()
        self._spawn(n)
        self._advance_to(time.time())
        self._make_dark(3)

    def _speeds(self) -> None:
        p = Path("data/external/ais/speed_by_type.json")
        if p.exists():
            st = json.loads(p.read_text())["speed_by_type"]
            for k, src in (("fishing", "fishing_boat"), ("cargo", "cargo"), ("tanker", "tanker")):
                if src in st:
                    s, l = TYPES[k][0], TYPES[k][3]
                    TYPES[k] = (s, st[src]["median_kn"], (st[src]["p90_kn"] - st[src]["p10_kn"]) / 2.56, l)

    def _spawn(self, n: int) -> None:
        names = list(gz.VESSEL_NAMES)
        kinds, weights = zip(*[(k, v[0]) for k, v in TYPES.items()])
        for i in range(n):
            vt = self.rng.choices(kinds, weights)[0]
            flag, mid, _ = self.rng.choices(FLAGS, [f[2] for f in FLAGS])[0]
            if vt in ("fishing", "dhow"):
                flag, mid = "India", "419"
            lm = self.rng.choice(gz.LANDMARKS)
            far = (3, 25) if vt in ("fishing", "dhow", "pleasure", "tug") else (20, 140)
            for _ in range(20):
                lat, lon = destination(lm.lat, lm.lon, self.rng.uniform(*lm.seaward_bearing), self.rng.uniform(*far))
                if _in_sea(lat, lon):
                    break
            _, mu, sd, length = TYPES[vt]
            sog = max(0.5, self.rng.gauss(mu, sd))
            status = "fishing" if vt == "fishing" and self.rng.random() < 0.6 else "underway"
            if self.rng.random() < 0.06:
                status, sog = "anchored", 0.0
            mmsi = mid + f"{self.rng.randrange(10**6):06d}"
            name = (self.rng.choice(names) if self.rng.random() < 0.7 else f"{vt.upper()} {1000 + i}").upper()
            self.vessels[mmsi] = Vessel(mmsi, name, vt, flag, int(length * self.rng.uniform(0.7, 1.3)),
                                        self.rng.choice(PORTS), lat, lon, round(sog, 1),
                                        self.rng.uniform(0, 360), status, self.t)

    def _step(self, v: Vessel, dt: float) -> None:
        if v.status == "anchored" or not v.reporting:
            return
        if v.status == "fishing":  # trawling pattern: slow, frequent turns
            v.cog = (v.cog + self.rng.gauss(0, 25)) % 360
        else:
            v.cog = (v.cog + self.rng.gauss(0, 2)) % 360
        lat, lon = destination(v.lat, v.lon, v.cog, v.sog * dt / 3600)
        if not _in_sea(lat, lon):  # turn back from land / zone edge
            v.cog = (v.cog + 180 + self.rng.uniform(-40, 40)) % 360
            lat, lon = destination(v.lat, v.lon, v.cog, v.sog * dt / 3600)
            if not _in_sea(lat, lon):
                return
        v.lat, v.lon = lat, lon

    def _advance_to(self, now: float) -> None:
        while self.t + TRACK_STEP_S <= now:
            self.t += TRACK_STEP_S
            for v in self.vessels.values():
                self._step(v, TRACK_STEP_S)
                if v.reporting:
                    v.last_seen = self.t
                    v.track.append((self.t, round(v.lat, 5), round(v.lon, 5)))
                    if len(v.track) > HISTORY_S // TRACK_STEP_S:
                        v.track.pop(0)

    def _make_dark(self, k: int) -> None:
        """A few vessels at sea went silent 35-90 min ago (transponder off or vessel lost)."""
        movers = [v for v in self.vessels.values() if v.status != "anchored"]
        for v in self.rng.sample(movers, k):
            v.reporting = False
            v.last_seen = time.time() - self.rng.uniform(35, 90) * 60
            v.track = [p for p in v.track if p[0] <= v.last_seen]
            if v.track:
                _, v.lat, v.lon = v.track[-1]

    # --- public API ------------------------------------------------------------

    def snapshot(self) -> list[dict]:
        with self.lock:
            now = time.time()
            self._advance_to(now)
            return [{"mmsi": v.mmsi, "name": v.name, "type": v.vtype, "lat": round(v.lat, 5), "lon": round(v.lon, 5),
                     "sog": v.sog, "cog": round(v.cog), "status": v.status, "dark": v.is_dark(now),
                     "incident_id": v.incident_id} for v in self.vessels.values()]

    def plain(self, mmsi: str, incidents: list[dict]) -> dict | None:
        """The ship in plain words for the ship card: what, where it is heading, how far from the
        nearest open incident and how soon it could get there."""
        d = self.detail(mmsi)
        if d is None:
            return None
        compass = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
        kind = {"fishing": "fishing boat", "dhow": "dhow", "cargo": "cargo ship", "tanker": "tanker",
                "passenger": "passenger ship", "tug": "tug", "pleasure": "pleasure boat"}.get(d["vtype"], "vessel")
        age = d["age_s"]
        heard = "just now" if age < 90 else f"{round(age / 60)} minutes ago" if age < 5400 else f"{round(age / 3600)} hours ago"
        status = ("Not heard for over 30 minutes: transponder off or in trouble" if d["dark"]
                  else "At anchor" if d["status"] == "anchored" else "In distress" if d["status"] == "in_distress"
                  else "Fishing, reporting normally" if d["status"] == "fishing" else "Under way, reporting normally")
        nearest = None
        for inc in incidents:
            if inc.get("lat") is None:
                continue
            nm = haversine_nm(d["lat"], d["lon"], inc["lat"], inc["lon"])
            if nearest is None or nm < nearest["distance_nm"]:
                speed = max(d["sog"], TYPES.get(d["vtype"], (0, 6.0))[1] * 0.8, 3.0)
                nearest = {"vessel": inc.get("vessel") or "the casualty", "incident_id": inc["id"],
                           "distance_nm": round(nm, 1), "eta_min": round(nm / speed * 60)}
        if nearest and nearest["distance_nm"] > 60:  # too far to help: don't suggest it
            nearest = None
        moving = d["sog"] >= 0.5 and not d["dark"]
        sentence = (f"Heading {compass[int((d['cog'] + 22.5) // 45) % 8]} at {d['sog']:.0f} knots" if moving
                    else "Not moving" if not d["dark"] else "Position last known")
        if nearest:
            sentence += (f", about {nearest['distance_nm']:.0f} nautical miles from {nearest['vessel']}. "
                         f"It could reach them in {nearest['eta_min'] // 60} h {nearest['eta_min'] % 60} min." if nearest["eta_min"] >= 60
                         else f", about {nearest['distance_nm']:.0f} nautical miles from {nearest['vessel']}. It could reach them in {nearest['eta_min']} min.")
        else:
            sentence += ". No open incident within 60 nautical miles."
        flag = "Indian" if d["flag"] == "India" else d["flag"]
        return {"mmsi": d["mmsi"], "name": d["name"].title(), "kind": kind,
                "subtitle": f"{flag} {kind}" + (f" · {d['length_m']} m" if d["length_m"] else ""),
                "sentence": sentence, "status": status, "dark": d["dark"], "last_heard": heard,
                "going_to": d["destination"], "area": d["zone"] or "outside Indian zones", "nearest_incident": nearest,
                "track": d["track"], "lat": d["lat"], "lon": d["lon"],
                "technical": {"mmsi": d["mmsi"], "flag": d["flag"], "course_deg": round(d["cog"]), "speed_kn": round(d["sog"], 1),
                              "length_m": d["length_m"], "type": d["vtype"]},
                "source": "Simulated AIS traffic (150 vessels, speeds from real AIS data). A live AIS feed plugs in "
                          "through Fleet.ingest without other changes."}

    def detail(self, mmsi: str) -> dict | None:
        with self.lock:
            v = self.vessels.get(mmsi)
            if v is None:
                return None
            now = time.time()
            d = v.summary(now)
            d["track"] = [[lat, lon] for _, lat, lon in v.track[-180:]]
            d["track_start"] = v.track[0][0] if v.track else None
            return d

    def near(self, lat: float, lon: float, radius_nm: float = 30.0, k: int = 8) -> list[dict]:
        """Ships of opportunity: nearest reporting vessels with an ETA (vectorised haversine k-NN).

        A BallTree gives the same answer in O(log n) per query; at a few thousand
        vessels the vectorised scan is faster and has no index to rebuild as ships move.
        """
        with self.lock:
            live = [v for v in self.vessels.values() if v.reporting and v.status != "in_distress"]
            if not live:
                return []
            p = np.radians([[v.lat, v.lon] for v in live])
            la, lo = math.radians(lat), math.radians(lon)
            a = np.sin((p[:, 0] - la) / 2) ** 2 + math.cos(la) * np.cos(p[:, 0]) * np.sin((p[:, 1] - lo) / 2) ** 2
            dist = 2 * np.arcsin(np.sqrt(a))
            idx = np.argsort(dist)[: k * 2]
            out = []
            for d, i in zip(dist[idx], idx):
                nm = float(d) * 3440.065
                if nm > radius_nm:
                    break
                v = live[int(i)]
                speed = max(v.sog, TYPES[v.vtype][1] * 0.8, 3.0)
                out.append({"mmsi": v.mmsi, "name": v.name, "type": v.vtype, "distance_nm": round(nm, 1),
                            "eta_min": round(nm / speed * 60), "lat": v.lat, "lon": v.lon})
            return out[:k]

    def has_track(self, name, mmsi) -> bool:
        with self.lock:
            if mmsi and mmsi in self.vessels and self.vessels[mmsi].status != "in_distress":
                return True
            return bool(name) and any(v.name.lower() == name.lower() and v.status != "in_distress"
                                      for v in self.vessels.values())

    def dark(self) -> list[dict]:
        now = time.time()
        with self.lock:
            return [v.summary(now) for v in self.vessels.values() if v.is_dark(now)]

    def link_incident(self, incident_id: str, name: str | None, mmsi: str | None, lat: float | None,
                      lon: float | None) -> dict | None:
        """Match a distress call to a live track (MMSI exact, else name, else create a distress contact)."""
        with self.lock:
            hit = self.vessels.get(mmsi) if mmsi else None
            if hit is None and name:
                cands = [v for v in self.vessels.values() if v.name.lower() == name.lower()]
                if cands and lat is not None:
                    cands.sort(key=lambda v: haversine_nm(v.lat, v.lon, lat, lon))
                hit = cands[0] if cands else None
            if hit is None and lat is not None:
                mm = mmsi or f"99{abs(hash(incident_id)) % 10**7:07d}"
                hit = Vessel(mm, (name or "UNKNOWN CALLER").upper(), "unknown", "?", 0, "-", lat, lon, 0.0, 0.0,
                             "in_distress", time.time(), track=[(time.time(), lat, lon)])
                self.vessels[mm] = hit
            if hit:
                hit.status, hit.incident_id = "in_distress", incident_id
            return {"mmsi": hit.mmsi, "name": hit.name} if hit else None

    def ingest(self, mmsi: str, lat: float, lon: float, sog: float, cog: float, ts: float | None = None, **static) -> None:
        """Entry point for a real AIS feed."""
        ts = ts or time.time()
        with self.lock:
            v = self.vessels.get(mmsi)
            if v is None:
                v = Vessel(mmsi, static.get("name", mmsi), static.get("vtype", "unknown"), static.get("flag", "?"),
                           static.get("length_m", 0), static.get("destination", "-"), lat, lon, sog, cog)
                self.vessels[mmsi] = v
            v.lat, v.lon, v.sog, v.cog, v.last_seen, v.reporting = lat, lon, sog, cog, ts, True
            v.track.append((ts, lat, lon))


_fleet: Fleet | None = None


def fleet() -> Fleet:
    global _fleet
    if _fleet is None:
        _fleet = Fleet()
    return _fleet
