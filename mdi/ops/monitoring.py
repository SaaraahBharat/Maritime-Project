"""Live drift check: are today's calls like the data the models were validated on?

Uses the reference distribution saved by scripts/monitoring_demo.py and the label-free
signals of every incident in the store (mean field confidence, incident confidence,
missing critical fields). PSI > 0.25 or a KS p-value < 0.01 on 30+ calls raises a flag.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from mdi.ops import store

REF = Path(__file__).resolve().parents[2] / "reports/monitoring.json"
MIN_CALLS = 30


def _psi(ref: np.ndarray, cur: np.ndarray) -> float:
    from scripts.monitoring_demo import psi  # same definition as the offline experiment

    return psi(ref, cur)


def live_status(window: int = 200) -> dict:
    if not REF.exists():
        return {"available": False, "reason": "run scripts/monitoring_demo.py to build the reference"}
    ref = json.loads(REF.read_text())["reference_samples"]
    rows = store.rows("SELECT data FROM incidents ORDER BY updated DESC LIMIT ?", (window,))
    cur = {"mean_conf": [], "incident_conf": [], "missing": []}
    langs: dict[str, int] = {}
    for r in rows:
        d = json.loads(r["data"] or "{}")
        rep = d.get("report") or {}
        confs = [f.get("confidence", 0) for f in (rep.get("fields") or {}).values() if isinstance(f, dict)]
        if not confs:
            continue
        cur["mean_conf"].append(float(np.mean(confs)))
        cur["incident_conf"].append(float(((rep.get("fields") or {}).get("incident_types") or {}).get("confidence", 0)))
        cur["missing"].append(float(len(rep.get("missing_fields") or [])))
        lang = d.get("language", "en")
        langs[lang] = langs.get(lang, 0) + 1
    n = len(cur["mean_conf"])
    signals = []
    for k, vals in cur.items():
        if not vals:
            continue
        a, b = np.array(ref[k]), np.array(vals)
        p = _psi(a, b)
        ks = float(ks_2samp(a, b).pvalue)
        signals.append({"signal": k, "psi": round(p, 3), "ks_p": float(f"{ks:.3g}"), "live_mean": round(float(b.mean()), 3),
                        "ref_mean": round(float(a.mean()), 3),
                        "flag": n >= MIN_CALLS and (p > 0.25 or ks < 0.01)})
    return {"available": True, "calls": n, "enough_data": n >= MIN_CALLS, "languages": langs, "signals": signals,
            "drift": any(s["flag"] for s in signals)}
