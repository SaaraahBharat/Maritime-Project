"""Model monitoring: detect when live calls stop looking like the data the models were built on.

Experiment: a stream of calls that starts clean (test split) and, at call T, switches to a
"noisy radio site": the same kind of calls with heavier ASR-style corruption (dropped,
swapped and misheard words, mdi/data/noise_text.py). Per call we log what the system
already knows without any labels: mean field confidence, incident-classifier confidence
and number of missing critical fields.

Detectors (all label-free except the last):
* PSI (population stability index) of each signal, reference vs window: > 0.1 watch, > 0.25 act.
* Kolmogorov-Smirnov two-sample test, reference vs window.
* One-sided CUSUM on the standardised mean confidence: S_t = max(0, S_{t-1} + (mu0 - x_t)/sigma0 - k),
  alarm when S_t > h (k = 0.5, h = 5): how many calls after the shift until the alarm.
* Calibration drift: expected calibration error of severity on each window (needs labels,
  so in deployment it runs on the operator-verified subset).

The reference quantiles are saved so the console can score live calls (mdi/ops/monitoring.py).

    python scripts/monitoring_demo.py
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from mdi.data.noise_text import corrupt
from mdi.nlp.models import expected_calibration_error
from mdi.pipeline import Pipeline
from mdi.schema import CRITICAL_FIELDS

SIGNALS = ["mean_conf", "incident_conf", "missing"]
NOISY_WER = 0.3  # a radio site somewhat worse than the reference, not a broken one


def signals(rep) -> dict:
    confs = [f.confidence for f in rep.fields.values()]
    return {"mean_conf": float(np.mean(confs)) if confs else 0.0,
            "incident_conf": float(max(rep.incident_proba.values())) if rep.incident_proba else 0.0,
            "missing": float(len(rep.missing_fields))}


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # discrete signal (e.g. counts): one bin per value
        vals = np.unique(np.concatenate([ref, cur]))
        r = np.array([(ref == v).mean() for v in vals])
        c = np.array([(cur == v).mean() for v in vals])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())


def cusum_lower(x: np.ndarray, mu0: float, sd0: float, k: float = 0.5, h: float = 5.0) -> tuple[list[float], int | None]:
    s, path, alarm = 0.0, [], None
    for t, v in enumerate(x):
        s = max(0.0, s + (mu0 - v) / sd0 - k)
        path.append(round(s, 3))
        if alarm is None and s > h:
            alarm = t
    return path, alarm


def main() -> None:
    t0 = time.time()
    pipe = Pipeline.load()
    rows = [json.loads(l) for l in open("data/synthetic/test.jsonl", encoding="utf-8")]
    rng = random.Random(0)
    rng.shuffle(rows)
    ref_rows, clean_rows, noisy_rows = rows[:500], rows[500:800], rows[800:1100]

    def run(rs, noise: float):
        sig, probs, ys = [], [], []
        for d in rs:
            t = corrupt(d["transcript"], noise, rng) if noise else d["transcript"]
            rep = pipe.extract(t)
            sig.append(signals(rep))
            if rep.severity_proba:
                probs.append([rep.severity_proba[k] for k in (1, 2, 3, 4)])
                ys.append(d["incident"]["severity"] - 1)
        return sig, np.array(probs), np.array(ys)

    ref, ref_p, ref_y = run(ref_rows, 0.0)
    clean, clean_p, clean_y = run(clean_rows, 0.0)
    noisy, noisy_p, noisy_y = run(noisy_rows, NOISY_WER)
    stream = clean + noisy
    shift_at = len(clean)

    R = {k: np.array([s[k] for s in ref]) for k in SIGNALS}
    C = {k: np.array([s[k] for s in clean]) for k in SIGNALS}
    N = {k: np.array([s[k] for s in noisy]) for k in SIGNALS}
    table = []
    for k in SIGNALS:
        table.append({"signal": k, "psi_clean": round(psi(R[k], C[k]), 4), "psi_noisy": round(psi(R[k], N[k]), 4),
                      "ks_p_clean": float(f"{ks_2samp(R[k], C[k]).pvalue:.3g}"),
                      "ks_p_noisy": float(f"{ks_2samp(R[k], N[k]).pvalue:.3g}"),
                      "ref_mean": round(float(R[k].mean()), 4), "noisy_mean": round(float(N[k].mean()), 4)})
    x = np.array([s["mean_conf"] for s in stream])
    path, alarm = cusum_lower(x, float(R["mean_conf"].mean()), float(R["mean_conf"].std() + 1e-9))
    false_alarm = alarm is not None and alarm < shift_at
    ece = {"reference": round(expected_calibration_error(ref_p, ref_y), 4),
           "clean_window": round(expected_calibration_error(clean_p, clean_y), 4),
           "noisy_window": round(expected_calibration_error(noisy_p, noisy_y), 4)}
    acc = {"clean_window": round(float((clean_p.argmax(1) == clean_y).mean()), 4),
           "noisy_window": round(float((noisy_p.argmax(1) == noisy_y).mean()), 4)}
    # rolling mean for the chart
    roll = np.convolve(x, np.ones(20) / 20, mode="valid").round(4).tolist()
    out = {"setup": {"reference_calls": len(ref), "stream_calls": len(stream), "shift_at_call": shift_at,
                     "noisy_site": f"ASR-style corruption, word error rate {NOISY_WER} on caller speech"},
           "drift_table": table, "cusum": {"k": 0.5, "h": 5.0, "alarm_at_call": alarm, "false_alarm": false_alarm,
                                           "delay_calls": None if alarm is None or false_alarm else alarm - shift_at,
                                           "path": path},
           "stream_mean_conf_rolling20": roll, "calibration_ece": ece, "severity_accuracy": acc,
           "reference_quantiles": {k: np.quantile(R[k], np.linspace(0, 1, 11)).round(5).tolist() for k in SIGNALS},
           "reference_samples": {k: R[k].round(4).tolist() for k in SIGNALS},
           "seconds": round(time.time() - t0)}
    Path("reports/monitoring.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("stream_mean_conf_rolling20", "reference_quantiles", "reference_samples")}
                     | {"cusum": {k: v for k, v in out["cusum"].items() if k != "path"}}, indent=1))


if __name__ == "__main__":
    main()
