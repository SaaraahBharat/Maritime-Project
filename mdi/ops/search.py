"""Bayesian search planning (search theory as used in SAR and the Air France 447 search).

Prior: the Monte Carlo drift cloud on a grid around the datum, smoothed and blended with a
Gaussian whose spread matches the conformal 90% radius (Monte Carlo alone is overconfident,
see scripts/validate_drift.py).

Detection: a unit with sweep width W searching at track spacing S achieves coverage C = W/S;
under the exponential (random-search) detection law the probability of detection is
POD = 1 - exp(-C) (Koopman). Sweep widths depend on the unit and on the search object
(a person in the water is far harder to see than a boat).

Update after an unsuccessful search of cells A (Bayes' rule):
    p_i' = p_i (1 - POD_i) / (1 - sum_j p_j POD_j)
Probability of success so far: POS = 1 - sum_i p0_i * prod_k (1 - POD_ik).
Allocation: each next search goes where it buys the most probability of success, i.e. the
unit-sized window with the largest sum of p_i * POD (greedy optimal search).

For the demo the casualty's true position is drawn once from the prior and kept server-side;
a search of its cell finds it with probability POD, so the simulation is statistically honest.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

N = 24  # grid is N x N cells
# sweep width (nm) by unit and search object
SWEEP_NM = {"helicopter": {"person": 0.5, "craft": 2.0}, "boat": {"person": 0.3, "craft": 1.0},
            "ship": {"person": 0.4, "craft": 1.5}, "vessel_of_opportunity": {"person": 0.2, "craft": 0.8}}
SPACING_NM = {"helicopter": {"person": 0.3, "craft": 1.0}, "boat": {"person": 0.2, "craft": 0.5},
              "ship": {"person": 0.5, "craft": 1.5}, "vessel_of_opportunity": {"person": 0.4, "craft": 1.0}}
SEARCH_SPEED_KN = {"helicopter": 70.0, "boat": 15.0, "ship": 10.0, "vessel_of_opportunity": 8.0}
LEG_HOURS = 0.2  # each sweep = 12 minutes of searching (one map update)


def pod(kind: str, target: str) -> float:
    c = SWEEP_NM.get(kind, SWEEP_NM["boat"])[target] / SPACING_NM.get(kind, SPACING_NM["boat"])[target]
    return 1.0 - math.exp(-c)


def _nm_to_deg(lat0: float) -> tuple[float, float]:
    return 1 / 60, 1 / (60 * math.cos(math.radians(lat0)))


def create(particles: np.ndarray, datum: tuple[float, float], r90_nm: float, target: str, seed: int = 0) -> dict:
    lat0, lon0 = datum
    dlat, dlon = _nm_to_deg(lat0)
    half = max(1.5, 1.3 * r90_nm)
    cell = 2 * half / N
    x = (particles[:, 1] - lon0) / dlon  # nm east
    y = (particles[:, 0] - lat0) / dlat  # nm north
    edges = np.linspace(-half, half, N + 1)
    hist, _, _ = np.histogram2d(y, x, bins=[edges, edges])
    hist = gaussian_filter(hist / max(hist.sum(), 1), 1.0)
    cy = (edges[:-1] + edges[1:]) / 2
    yy, xx = np.meshgrid(cy, cy, indexing="ij")
    sigma = max(r90_nm / 2.146, cell)  # 2.146 sigma radius contains 90% of a 2-D Gaussian
    gauss = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    prior = 0.7 * hist / hist.sum() + 0.3 * gauss / gauss.sum()
    prior /= prior.sum()
    rng = np.random.default_rng(seed)
    truth = int(rng.choice(N * N, p=prior.ravel()))
    return {"lat0": lat0, "lon0": lon0, "half_nm": half, "cell_nm": cell, "target": target,
            "prior": prior.ravel().round(8).tolist(), "post": prior.ravel().round(8).tolist(),
            "miss": [1.0] * (N * N), "sweeps": [], "truth": truth, "found": None, "rng_seed": seed}


def _window(post: np.ndarray, k: int) -> tuple[int, int]:
    """Top-left cell of the k x k window with the largest probability mass (2-D prefix sums)."""
    s = np.pad(post, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    i, j = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return int(i), int(j)


def unit_window(state: dict, kind: str) -> int:
    area = SEARCH_SPEED_KN.get(kind, 10.0) * SPACING_NM.get(kind, SPACING_NM["boat"])[state["target"]] * LEG_HOURS
    return int(min(N, max(2, round(math.sqrt(area) / state["cell_nm"]))))


def next_area(state: dict, kind: str) -> dict:
    post = np.array(state["post"]).reshape(N, N)
    k = unit_window(state, kind)
    i, j = _window(post, k)
    gain = float(post[i:i + k, j:j + k].sum() * pod(kind, state["target"]))
    return {"i": i, "j": j, "k": k, "kind": kind, "pod": round(pod(kind, state["target"]), 3),
            "expected_gain": round(gain, 4), "polygon": _rect(state, i, j, k)}


def sweep(state: dict, kind: str, unit: str, rng: np.random.Generator | None = None) -> dict:
    """Search the best window for this unit; update the map. Returns the sweep record."""
    if state.get("found"):
        return {"skipped": True}
    area = next_area(state, kind)
    i, j, k, p = area["i"], area["j"], area["k"], area["pod"]
    post = np.array(state["post"]).reshape(N, N)
    miss = np.array(state["miss"]).reshape(N, N)
    rng = rng or np.random.default_rng(state["rng_seed"] + len(state["sweeps"]) + 1)
    ti, tj = divmod(state["truth"], N)
    found = (i <= ti < i + k and j <= tj < j + k) and rng.random() < p
    mask = np.zeros((N, N))
    mask[i:i + k, j:j + k] = p
    miss *= 1 - mask
    if not found:
        post = post * (1 - mask)
        post /= post.sum()
    prior = np.array(state["prior"]).reshape(N, N)
    pos = float(1 - (prior * miss).sum())
    rec = {"unit": unit, "kind": kind, "i": i, "j": j, "k": k, "pod": p, "found": bool(found),
           "pos_after": round(pos, 4), "polygon": area["polygon"]}
    state["post"], state["miss"] = post.ravel().round(8).tolist(), miss.ravel().round(8).tolist()
    state["sweeps"].append(rec)
    if found:
        lat, lon = _cell_centre(state, ti, tj)
        state["found"] = {"unit": unit, "lat": round(lat, 4), "lon": round(lon, 4), "after_sweeps": len(state["sweeps"])}
    return rec


def _cell_centre(state: dict, i: int, j: int) -> tuple[float, float]:
    dlat, dlon = _nm_to_deg(state["lat0"])
    y = -state["half_nm"] + (i + 0.5) * state["cell_nm"]
    x = -state["half_nm"] + (j + 0.5) * state["cell_nm"]
    return state["lat0"] + y * dlat, state["lon0"] + x * dlon


def _rect(state: dict, i: int, j: int, k: int) -> list[list[float]]:
    dlat, dlon = _nm_to_deg(state["lat0"])
    y0, x0 = -state["half_nm"] + i * state["cell_nm"], -state["half_nm"] + j * state["cell_nm"]
    y1, x1 = y0 + k * state["cell_nm"], x0 + k * state["cell_nm"]
    pts = [(y0, x0), (y0, x1), (y1, x1), (y1, x0), (y0, x0)]
    return [[round(state["lon0"] + x * dlon, 5), round(state["lat0"] + y * dlat, 5)] for y, x in pts]


def public(state: dict, kinds: list[str] | None = None) -> dict:
    """What the console shows: cells with probability, searched boxes, next box, POS (truth hidden)."""
    post = np.array(state["post"]).reshape(N, N)
    prior = np.array(state["prior"]).reshape(N, N)
    miss = np.array(state["miss"]).reshape(N, N)
    top = post.max() or 1
    cells = []
    for i in range(N):
        for j in range(N):
            if post[i, j] > top * 0.02:
                lat, lon = _cell_centre(state, i, j)
                cells.append([round(lat, 5), round(lon, 5), round(float(post[i, j] / top), 3)])
    kinds = kinds or ["helicopter"]
    return {"cells": cells, "cell_nm": round(state["cell_nm"], 3), "target": state["target"],
            "pos": round(float(1 - (prior * miss).sum()), 4), "sweeps": state["sweeps"][-12:],
            "n_sweeps": len(state["sweeps"]), "found": state.get("found"),
            "next": None if state.get("found") else next_area(state, kinds[0]),
            "extent_nm": round(2 * state["half_nm"], 2)}
