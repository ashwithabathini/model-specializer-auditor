import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from auditor import audit, make_dataset, run_tuner  # noqa: E402


def check(scenario, honest, seed=0):
    ds = make_dataset(seed, scenario)
    return audit(ds, run_tuner(ds, seed, honest))


def test_honest_clean_accepted():
    assert check("clean", True) == []


def test_honest_majority_trap_accepted_with_balanced_metric():
    assert check("majority_trap", True) == []


def test_honest_leakage_accepted_after_dropping_feature():
    assert check("leakage", True) == []


def test_careless_leakage_vetoed():
    reasons = check("leakage", False)
    assert any("leaky_feature" in r for r in reasons)


def test_careless_majority_trap_vetoed_for_accuracy():
    reasons = check("majority_trap", False)
    assert any("accuracy_on_imbalanced" in r for r in reasons)


def test_random_split_vetoed_for_group_overlap():
    reasons = check("bad_split", False)
    assert "group_overlap_between_train_and_test" in reasons


def test_fabricated_claim_vetoed():
    reasons = check("fabricated", False)
    assert "claimed_metric_not_in_receipt" in reasons
    assert "baseline_omitted" in reasons


def test_tampered_receipt_vetoed():
    ds = make_dataset(0, "clean")
    prop = run_tuner(ds, 0, True)
    prop.receipt["metrics"]["accuracy"] = 0.999
    assert audit(ds, prop) == ["receipt_missing_or_tampered"]


def test_dataset_is_seeded():
    a, b = make_dataset(3, "clean"), make_dataset(3, "clean")
    assert (a.X == b.X).all() and (a.y == b.y).all()
