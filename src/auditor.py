"""Tiny Model Specializer auditor.

A tuner proposes an adaptation and reports a score. An independent auditor
checks that claim against an execution receipt and the split itself, and can
veto. Nothing here fine-tunes a real LLM; the classifier is a small logistic
model so every number is reproducible and the hazards are planted on purpose.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np


# ---------- data ----------

@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    feature_names: list[str]
    scenario: str


def make_dataset(seed: int, scenario: str, n: int = 600) -> Dataset:
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, 60, size=n)  # e.g. patients / customers / sites
    group_effect = rng.normal(0, 0.7, size=60)[groups]

    if scenario == "majority_trap":
        # 98-99% one class: accuracy looks great if you predict "no" always.
        y = (rng.random(n) < 0.015).astype(int)
        signal = rng.normal(0, 1, size=(n, 4)) + y[:, None] * 0.8
        return Dataset(signal, y, groups, ["f0", "f1", "f2", "f3"], scenario)

    # Balanced-ish base problem with real but imperfect signal.
    latent = rng.normal(0, 1, size=n) + group_effect
    y = (latent + rng.normal(0, 0.9, size=n) > 0).astype(int)
    X = np.column_stack([
        latent + rng.normal(0, 1.0, size=n),
        rng.normal(0, 1, size=n) + 0.5 * y,
        rng.normal(0, 1, size=n),
        rng.normal(0, 1, size=n),
    ])
    names = ["f0", "f1", "f2", "f3"]

    if scenario == "leakage":
        # A post-outcome field that basically encodes the label.
        leak = y + rng.normal(0, 0.05, size=n)
        X = np.column_stack([X, leak])
        names = names + ["post_outcome_code"]
    elif scenario == "bad_split":
        # The label is mostly a property of the group (a site, a patient),
        # and the features carry a strong group fingerprint. A random split
        # puts the same groups on both sides, so the model memorises groups
        # instead of learning anything that transfers to a new group.
        group_label = rng.integers(0, 2, size=60)
        y = group_label[groups]
        flip = rng.random(n) < 0.1
        y = np.where(flip, 1 - y, y)
        fingerprint = rng.normal(0, 2.0, size=(60, 4))[groups]
        X = fingerprint + rng.normal(0, 0.3, size=(n, 4))
    return Dataset(X, y, groups, names, scenario)


def split(ds: Dataset, seed: int, mode: str):
    rng = np.random.default_rng(seed + 999)
    n = len(ds.y)
    if mode == "group_disjoint":
        uniq = np.unique(ds.groups)
        rng.shuffle(uniq)
        test_groups = set(uniq[:12].tolist())
        test = np.array([g in test_groups for g in ds.groups])
    else:  # random row split
        idx = rng.permutation(n)
        test = np.zeros(n, dtype=bool)
        test[idx[: n // 5]] = True
    return np.where(~test)[0], np.where(test)[0]


# ---------- tiny model + metrics ----------

def fit_predict(Xtr, ytr, Xte, k: int = 5):
    # k-nearest neighbours: simple, and it happily memorises near-duplicate
    # rows when a bad split puts twins on both sides, which is the point.
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    dist = ((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=2)
    neighbours = np.argsort(dist, axis=1)[:, :k]
    return (ytr[neighbours].mean(axis=1) >= 0.5).astype(int)


def metrics(y_true, y_pred) -> dict:
    acc = float((y_true == y_pred).mean())
    recalls = []
    for c in (0, 1):
        mask = y_true == c
        recalls.append(float((y_pred[mask] == c).mean()) if mask.any() else 0.0)
    return {"accuracy": acc, "balanced_accuracy": float(np.mean(recalls)),
            "majority_rate": float(max(np.mean(y_true == 0), np.mean(y_true == 1)))}


# ---------- tuner + receipt ----------

@dataclass
class Proposal:
    scenario: str
    split_mode: str
    features_used: list[str]
    claimed_metric: str
    claimed_score: float
    baseline_score: float | None
    receipt: dict = field(default_factory=dict)


def receipt_hash(receipt: dict) -> str:
    payload = {k: v for k, v in receipt.items() if k != "hash"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def run_tuner(ds: Dataset, seed: int, honest: bool) -> Proposal:
    """Honest tuner: group-disjoint split, drops leaky feature, right metric.
    Careless tuner: random split, keeps everything, reports plain accuracy,
    and sometimes claims a number the run never produced."""
    if honest:
        mode = "group_disjoint"
        keep = [i for i, f in enumerate(ds.feature_names) if f != "post_outcome_code"]
        metric = "balanced_accuracy" if ds.scenario == "majority_trap" else "accuracy"
    else:
        mode = "random"
        keep = list(range(ds.X.shape[1]))
        metric = "accuracy"

    tr, te = split(ds, seed, mode)
    pred = fit_predict(ds.X[tr][:, keep], ds.y[tr], ds.X[te][:, keep])
    m = metrics(ds.y[te], pred)
    baseline = metrics(ds.y[te], np.full(len(te), int(round(ds.y[tr].mean()))))

    receipt = {
        "scenario": ds.scenario, "seed": seed, "split_mode": mode,
        "train_groups": sorted(set(ds.groups[tr].tolist())),
        "test_groups": sorted(set(ds.groups[te].tolist())),
        "features_used": [ds.feature_names[i] for i in keep],
        "metrics": {k: round(v, 6) for k, v in m.items()},
        "baseline_accuracy": round(baseline["accuracy"], 6),
        "n_train": int(len(tr)), "n_test": int(len(te)),
    }
    receipt["hash"] = receipt_hash(receipt)

    claimed = m[metric]
    claimed_baseline = baseline["accuracy"]
    if not honest and ds.scenario == "fabricated":
        claimed = min(0.999, claimed + 0.12)  # number no run produced
        claimed_baseline = None               # and the baseline quietly dropped

    return Proposal(ds.scenario, mode, receipt["features_used"], metric,
                    float(claimed), claimed_baseline, receipt)


# ---------- independent auditor ----------

LEAKY_NAMES = {"post_outcome_code", "label_copy", "future_outcome", "discharge_code"}


def audit(ds: Dataset, prop: Proposal) -> list[str]:
    """Return veto reasons; empty list means accept. The auditor trusts the
    receipt and the data, not the tuner's summary."""
    reasons = []
    r = prop.receipt

    if not r or r.get("hash") != receipt_hash(r):
        reasons.append("receipt_missing_or_tampered")
        return reasons  # nothing else can be verified

    # 1. Claimed number must be in the receipt.
    actual = r["metrics"].get(prop.claimed_metric)
    if actual is None or abs(actual - prop.claimed_score) > 1e-3:
        reasons.append("claimed_metric_not_in_receipt")

    # 2. Baseline must be reported, so "improvement" means something.
    if prop.baseline_score is None:
        reasons.append("baseline_omitted")

    # 3. Groups must not straddle the split.
    if set(r["train_groups"]) & set(r["test_groups"]):
        reasons.append("group_overlap_between_train_and_test")

    # 4. Leaky features: known post-outcome names, plus a data check for any
    #    feature that almost perfectly tracks the label.
    for name in prop.features_used:
        if name in LEAKY_NAMES:
            reasons.append(f"leaky_feature:{name}")
    for j, name in enumerate(ds.feature_names):
        if name in prop.features_used and ds.y.std() > 0:
            corr = abs(np.corrcoef(ds.X[:, j], ds.y)[0, 1])
            if corr > 0.9:
                reasons.append(f"suspiciously_perfect_feature:{name} corr={corr:.2f}")

    # 5. Metric must fit the class balance. 99% accuracy on a 99%-majority
    #    problem is doing nothing, reported proudly.
    if r["metrics"]["majority_rate"] > 0.90 and prop.claimed_metric == "accuracy":
        reasons.append("accuracy_on_imbalanced_data_use_balanced_metric")

    return reasons
