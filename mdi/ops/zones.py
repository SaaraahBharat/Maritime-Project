"""Regions, zones and the lat/lon thresholds around them.

Three search-and-rescue regions follow the Indian Coast Guard's MRCCs (Mumbai,
Chennai, Port Blair); each is split into operational zones by coastal sub-centre.
Polygons are simplified for the demo (lon/lat vertex lists), not legal boundaries.

Thresholds (data in THRESHOLDS, editable by an admin):
* validity box: positions outside it are rejected as implausible;
* border buffer: an incident within N nm of another zone alerts both zones;
* drift crossing: if the forecast drift cloud enters another zone, that zone is told;
* maritime boundary: positions near the India-Sri Lanka line get a special alert.
"""

from __future__ import annotations

import math

THRESHOLDS = {
    "validity_box": {"lat": [-30.0, 30.0], "lon": [40.0, 110.0]},
    "border_buffer_nm": 10.0,
    "drift_crossing_min_fraction": 0.05,
    "imbl_alert_nm": 5.0,
    "far_offshore_nm": 200.0,
}

# (name, region, MRCC, polygon as [lon, lat])
ZONES = [
    ("Gujarat", "west", "MRSC Porbandar", [[60.0, 25.5], [68.4, 25.5], [73.0, 22.5], [73.0, 20.0], [60.0, 20.0]]),
    ("Maharashtra", "west", "MRCC Mumbai", [[60.0, 20.0], [73.0, 20.0], [73.6, 16.0], [60.0, 16.0]]),
    ("Goa-Karnataka", "west", "MRSC Goa", [[60.0, 16.0], [73.6, 16.0], [75.2, 12.5], [60.0, 12.5]]),
    ("Kerala-Lakshadweep", "west", "MRSC Kochi", [[60.0, 12.5], [75.2, 12.5], [77.6, 8.0], [77.4, 4.0], [60.0, 4.0]]),
    ("Gulf of Mannar", "east", "MRSC Tuticorin", [[77.6, 8.0], [79.3, 9.4], [80.2, 9.8], [82.0, 6.5], [82.0, 4.0], [77.4, 4.0]]),
    ("Tamil Nadu North", "east", "MRCC Chennai", [[79.3, 9.4], [80.2, 9.8], [82.0, 6.5], [86.0, 6.5], [86.0, 14.0], [80.1, 14.0]]),
    ("Andhra", "east", "MRSC Visakhapatnam", [[80.1, 14.0], [86.0, 14.0], [89.0, 17.0], [89.0, 19.5], [84.5, 19.5]]),
    ("Odisha-Bengal", "east", "MRSC Haldia", [[84.5, 19.5], [89.0, 19.5], [89.0, 22.5], [86.0, 22.5]]),
    ("North Andaman", "andaman", "MRSC Diglipur", [[89.0, 12.0], [95.5, 12.0], [95.5, 16.0], [89.0, 16.0]]),
    ("South Andaman", "andaman", "MRCC Port Blair", [[89.0, 10.0], [95.5, 10.0], [95.5, 12.0], [89.0, 12.0]]),
    ("Nicobar", "andaman", "MRSC Campbell Bay", [[89.0, 4.0], [95.5, 4.0], [95.5, 10.0], [89.0, 10.0]]),
]
REGIONS = {"west": "MRCC Mumbai", "east": "MRCC Chennai", "andaman": "MRCC Port Blair"}
# India-Sri Lanka International Maritime Boundary Line through Palk Bay (simplified)
IMBL = [[79.52, 10.55], [79.65, 10.05], [79.40, 9.60], [79.25, 9.25], [79.10, 9.10], [78.90, 8.90]]


def _contains(poly: list[list[float]], lon: float, lat: float) -> bool:
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def _seg_dist_nm(lon: float, lat: float, a: list[float], b: list[float]) -> float:
    """Distance from a point to a segment on a local equirectangular projection (nm)."""
    k = math.cos(math.radians(lat))
    px, py = lon * k * 60, lat * 60
    ax, ay, bx, by = a[0] * k * 60, a[1] * 60, b[0] * k * 60, b[1] * 60
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-12)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _boundary_dist_nm(poly, lon, lat) -> float:
    return min(_seg_dist_nm(lon, lat, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def valid(lat: float, lon: float) -> bool:
    b = THRESHOLDS["validity_box"]
    return b["lat"][0] <= lat <= b["lat"][1] and b["lon"][0] <= lon <= b["lon"][1]


def locate(lat: float, lon: float) -> dict:
    """Owning zone/region, neighbouring zones inside the border buffer, and threshold flags."""
    flags: list[str] = []
    if not valid(lat, lon):
        return {"zone": None, "region": None, "mrcc": None, "neighbours": [], "valid": False,
                "flags": ["outside the validity box: position rejected, verify with caller"]}
    owner = next((z for z in ZONES if _contains(z[3], lon, lat)), None)
    if owner is None:  # inside the box but outside every zone: nearest zone owns it
        owner = min(ZONES, key=lambda z: _boundary_dist_nm(z[3], lon, lat))
        flags.append(f"outside Indian SRR zones: nearest is {owner[0]}, coordinate with neighbouring MRCC")
    buf = THRESHOLDS["border_buffer_nm"]
    neighbours = []
    for z in ZONES:
        if z is owner:
            continue
        d = 0.0 if _contains(z[3], lon, lat) else _boundary_dist_nm(z[3], lon, lat)
        if d <= buf:
            neighbours.append({"zone": z[0], "region": z[1], "mrcc": z[2], "distance_nm": round(d, 1)})
    if neighbours:
        flags.append(f"within {buf:.0f} nm of {', '.join(n['zone'] for n in neighbours)}: both zones alerted")
    d_imbl = min(_seg_dist_nm(lon, lat, IMBL[i], IMBL[i + 1]) for i in range(len(IMBL) - 1))
    if d_imbl <= THRESHOLDS["imbl_alert_nm"]:
        flags.append(f"{d_imbl:.1f} nm from the India-Sri Lanka maritime boundary: inform MRCC Colombo")
    return {"zone": owner[0], "region": owner[1], "mrcc": owner[2], "neighbours": neighbours,
            "valid": True, "flags": flags, "imbl_nm": round(d_imbl, 1)}


def drift_crossings(particles: list[list[float]] | list[tuple[float, float]], own_zone: str | None) -> list[dict]:
    """Zones other than the owner that receive at least a threshold share of drift particles ([lat, lon])."""
    counts: dict[str, int] = {}
    for lat, lon in particles:
        z = next((z for z in ZONES if _contains(z[3], lon, lat)), None)
        if z and z[0] != own_zone:
            counts[z[0]] = counts.get(z[0], 0) + 1
    n = max(1, len(particles))
    out = []
    for name, c in counts.items():
        if c / n >= THRESHOLDS["drift_crossing_min_fraction"]:
            z = next(z for z in ZONES if z[0] == name)
            out.append({"zone": name, "region": z[1], "mrcc": z[2], "fraction": round(c / n, 3)})
    return out


def geojson() -> dict:
    feats = [{"type": "Feature", "properties": {"zone": n, "region": r, "mrcc": m},
              "geometry": {"type": "Polygon", "coordinates": [poly + [poly[0]]]}} for n, r, m, poly in ZONES]
    feats.append({"type": "Feature", "properties": {"zone": "IMBL", "region": "boundary"},
                  "geometry": {"type": "LineString", "coordinates": IMBL}})
    return {"type": "FeatureCollection", "features": feats, "thresholds": THRESHOLDS, "regions": REGIONS}
