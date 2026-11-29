"""Effect of the safety layer (mdi/nlp/safety.py) on end-to-end severity triage.

Compares the calibrated model alone with model + IAMSAR severity floors on the
synthetic test split. Under-triage (predicted below the true severity) is the
error that costs lives, so it is reported alongside accuracy.

    python scripts/evaluate_safety.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, recall_score

from mdi.pipeline import Pipeline

LABELS = [1, 2, 3, 4]


def summary(gold: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "accuracy": round(float((pred == gold).mean()), 4),
        "recall": dict(zip(["LOW", "MODERATE", "HIGH", "CRITICAL"],
                           recall_score(gold, pred, labels=LABELS, average=None, zero_division=0).round(4).tolist())),
        "under_triage": int((pred < gold).sum()),
        "critical_as_low_or_moderate": int(((gold == 4) & (pred <= 2)).sum()),
        "over_triage": int((pred > gold).sum()),
        "confusion": confusion_matrix(gold, pred, labels=LABELS).tolist(),
    }


def main() -> None:
    pipe = Pipeline.load()
    rows = [json.loads(line) for line in open("data/synthetic/test.jsonl", encoding="utf-8")]
    gold, model, safe = [], [], []
    for d in rows:
        rep = pipe.extract(d["transcript"])
        gold.append(d["incident"]["severity"])
        model.append(int(np.argmax(list(rep.severity_proba.values()))) + 1 if rep.severity_proba else 0)
        safe.append(rep.severity or 0)
    gold, model, safe = map(np.array, (gold, model, safe))
    out = {"n": len(gold), "split": "synthetic test", "model": summary(gold, model), "with_safety_layer": summary(gold, safe)}
    Path("reports/safety_eval.json").write_text(json.dumps(out, indent=1))
    for k in ("model", "with_safety_layer"):
        s = out[k]
        print(f"{k:18s} acc {s['accuracy']:.3f}  recall {s['recall']}  under-triage {s['under_triage']}  "
              f"CRITICAL->LOW/MOD {s['critical_as_low_or_moderate']}")


if __name__ == "__main__":
    main()
