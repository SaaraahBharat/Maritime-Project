"""Active learning from operator corrections: which calls should an operator label first?

Deployed, every field an operator corrects becomes a training label (the audit log records
the original and the corrected value). Labels cost operator time, so the question is which
calls to ask about. This experiment compares, on the incident-type classifier:

* uncertainty sampling: ask about the calls the model is least sure of
  (mean binary entropy over the incident classes), and
* random sampling: ask about calls at random,

starting from a small seed set and adding a batch of labels per round, retraining each time
and scoring macro-F1 on the untouched test split. Several seeds give a mean and a 95% band.

The "operator" is simulated by revealing the gold label of a queried call, which is exactly
what a correction provides. Reported as a simulation in reports/active_learning.json.

    python scripts/active_learning.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from mdi.nlp.models import INCIDENT_CLASSES, IncidentClassifier, caller_text


def load(path: Path) -> tuple[list[str], list[list[str]]]:
    texts, labels = [], []
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        texts.append(caller_text(d["transcript"]) or d["transcript"])
        labels.append(d["incident"]["incident_types"])
    return texts, labels


WARM = 180  # labels collected at random before switching to uncertainty + diversity


def entropy_uncertainty(proba: np.ndarray) -> np.ndarray:
    p = np.clip(proba, 1e-6, 1 - 1e-6)
    return (-(p * np.log2(p) + (1 - p) * np.log2(1 - p))).mean(1)


def run(strategy: str, seed: int, pool_x, pool_y, test_x, test_y, mlb, seed_n: int, batch: int, rounds: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    n = len(pool_x)
    labelled = list(rng.choice(n, size=seed_n, replace=False))
    # make sure the seed set contains every class at least once (a classifier needs both labels)
    for c in INCIDENT_CLASSES:
        if not any(c in pool_y[i] for i in labelled):
            labelled.append(next(i for i in rng.permutation(n) if c in pool_y[i]))
    curve = []
    for r in range(rounds + 1):
        clf = IncidentClassifier().fit([pool_x[i] for i in labelled], [pool_y[i] for i in labelled])
        pred = mlb.transform(clf.predict(test_x))
        curve.append({"labels": len(labelled), "macro_f1": float(f1_score(test_y, pred, average="macro", zero_division=0))})
        if r == rounds:
            break
        rest = np.setdiff1d(np.arange(n), labelled)
        if strategy == "uncertainty":
            u = entropy_uncertainty(clf.predict_proba([pool_x[i] for i in rest]))
            pick = rest[np.argsort(-u)[:batch]]
        elif strategy == "warm start" and len(labelled) < WARM:
            pick = rng.choice(rest, size=batch, replace=False)  # random until the model's uncertainty means something
        elif strategy in ("uncertainty+diversity", "warm start"):
            # cluster the 10x most uncertain calls and take the most uncertain call of each cluster,
            # so one batch does not spend every label on near-duplicates or the same odd phrasing
            from sklearn.cluster import MiniBatchKMeans

            u = entropy_uncertainty(clf.predict_proba([pool_x[i] for i in rest]))
            cand = rest[np.argsort(-u)[:batch * 10]]
            cu = u[np.argsort(-u)[:batch * 10]]
            feats = clf.model.steps[0][1].transform([pool_x[i] for i in cand])
            km = MiniBatchKMeans(n_clusters=batch, random_state=seed, n_init=3).fit(feats)
            pick = np.array([cand[np.where(km.labels_ == c)[0][np.argmax(cu[km.labels_ == c])]]
                             for c in range(batch) if (km.labels_ == c).any()])
        else:
            pick = rng.choice(rest, size=batch, replace=False)
        labelled += list(pick)
    return curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--seed-n", type=int, default=30)
    ap.add_argument("--batch", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--skewed", action="store_true",
                    help="draw the pool with a realistic skew (mostly engine failures, few fires or man-overboard)")
    args = ap.parse_args()

    t0 = time.time()
    tx, ty = load(Path("data/synthetic/train.jsonl"))
    rng = np.random.default_rng(0)
    if args.skewed:  # real call logs are dominated by routine breakdowns
        share = {"engine_failure": 0.40, "grounding": 0.15, "medical": 0.12, "flooding": 0.10, "collision": 0.08,
                 "capsizing": 0.06, "fire": 0.05, "man_overboard": 0.04}
        w = np.array([max(share[c] for c in ty[i]) for i in range(len(tx))])
        idx = rng.choice(len(tx), size=min(args.pool, len(tx)), replace=False, p=w / w.sum())
    else:
        idx = rng.choice(len(tx), size=min(args.pool, len(tx)), replace=False)
    pool_x, pool_y = [tx[i] for i in idx], [ty[i] for i in idx]
    test_x, test_lab = load(Path("data/synthetic/test.jsonl"))
    mlb = MultiLabelBinarizer(classes=INCIDENT_CLASSES).fit([INCIDENT_CLASSES])
    test_y = mlb.transform(test_lab)

    results = {}
    for strategy in ("warm start", "uncertainty+diversity", "uncertainty", "random"):
        curves = [run(strategy, s, pool_x, pool_y, test_x, test_y, mlb, args.seed_n, args.batch, args.rounds)
                  for s in range(args.seeds)]
        f = np.array([[p["macro_f1"] for p in c] for c in curves])
        results[strategy] = {"labels": [p["labels"] for p in curves[0]], "mean": f.mean(0).round(4).tolist(),
                             "lo": (f.mean(0) - 1.96 * f.std(0, ddof=1) / np.sqrt(len(f))).round(4).tolist(),
                             "hi": (f.mean(0) + 1.96 * f.std(0, ddof=1) / np.sqrt(len(f))).round(4).tolist()}
        print(strategy, results[strategy]["mean"])

    full = IncidentClassifier().fit(pool_x, pool_y)
    full_f1 = float(f1_score(test_y, mlb.transform(full.predict(test_x)), average="macro", zero_division=0))
    u, rnd = np.array(results["uncertainty+diversity"]["mean"]), np.array(results["random"]["mean"])
    w = np.array(results["warm start"]["mean"])
    after = [i for i, l in enumerate(results["random"]["labels"]) if l > WARM]
    u_pure = np.array(results["uncertainty"]["mean"])
    target = 0.95 * full_f1
    need = {k: next((l for l, f in zip(results[k]["labels"], results[k]["mean"]) if f >= target), None) for k in results}
    out = {"simulation": "operator corrections simulated by revealing gold labels of queried calls",
           "model": "TF-IDF + one-vs-rest logistic regression (incident types)", "pool": len(pool_x),
           "test_n": len(test_x), "seeds": args.seeds, "batch": args.batch, "curves": results,
           "full_pool_macro_f1": round(full_f1, 4), "target_95pct_of_full": round(target, 4),
           "labels_to_reach_target": need,
           "mean_gain_over_random": round(float((u - rnd)[1:].mean()), 4),
           "warm_start_labels": WARM,
           "warm_start_gain_over_random_after_switch": round(float((w - rnd)[after].mean()), 4) if after else None,
           "final_f1": {k: v["mean"][-1] for k, v in results.items()},
           "mean_gain_pure_uncertainty_over_random": round(float((u_pure - rnd)[1:].mean()), 4),
           "note": "pure uncertainty sampling suffers from sampling bias with a small seed set (it keeps picking odd, "
                   "garbled calls); clustering the uncertain candidates restores diversity",
           "seconds": round(time.time() - t0)}
    out["pool_distribution"] = "skewed (realistic call mix)" if args.skewed else "balanced (synthetic generator)"
    path = Path("reports/active_learning.json")
    report = json.loads(path.read_text()) if path.exists() else {}
    report = report if "balanced" in report or "skewed" in report else {}
    report["skewed" if args.skewed else "balanced"] = out
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "curves"}, indent=1))


if __name__ == "__main__":
    main()
