import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from auditor import audit, make_dataset, run_tuner  # noqa: E402

SCENARIOS = ["clean", "leakage", "majority_trap", "bad_split", "fabricated"]
SEEDS = range(20)


def main():
    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            ds = make_dataset(seed, scenario)
            for honest in (True, False):
                prop = run_tuner(ds, seed, honest)
                reasons = audit(ds, prop)
                rows.append({
                    "scenario": scenario, "seed": seed,
                    "tuner": "honest" if honest else "careless",
                    "claimed_metric": prop.claimed_metric,
                    "claimed_score": round(prop.claimed_score, 4),
                    "receipt_accuracy": prop.receipt["metrics"]["accuracy"],
                    "receipt_balanced_accuracy": prop.receipt["metrics"]["balanced_accuracy"],
                    "majority_rate": prop.receipt["metrics"]["majority_rate"],
                    "vetoed": bool(reasons), "reasons": reasons,
                })

    def agg(scenario, tuner):
        sel = [r for r in rows if r["scenario"] == scenario and r["tuner"] == tuner]
        return {
            "runs": len(sel),
            "vetoed": sum(r["vetoed"] for r in sel),
            "mean_claimed": round(sum(r["claimed_score"] for r in sel) / len(sel), 4),
            "mean_receipt_accuracy": round(sum(r["receipt_accuracy"] for r in sel) / len(sel), 4),
            "mean_balanced_accuracy": round(sum(r["receipt_balanced_accuracy"] for r in sel) / len(sel), 4),
            "mean_majority_rate": round(sum(r["majority_rate"] for r in sel) / len(sel), 4),
        }

    summary = {s: {"honest": agg(s, "honest"), "careless": agg(s, "careless")}
               for s in SCENARIOS}
    careless = [r for r in rows if r["tuner"] == "careless"]
    honest = [r for r in rows if r["tuner"] == "honest"]
    summary["totals"] = {
        "careless_runs": len(careless),
        "careless_vetoed": sum(r["vetoed"] for r in careless),
        "honest_runs": len(honest),
        "honest_false_vetoes": sum(r["vetoed"] for r in honest),
        "veto_reasons": dict(Counter(
            reason.split(":")[0].split(" ")[0]
            for r in careless for reason in r["reasons"])),
    }

    os.makedirs("results", exist_ok=True)
    with open("results/summary.json", "w") as f:
        json.dump({"summary": summary, "runs": rows}, f, indent=2)

    for s in SCENARIOS:
        h, c = summary[s]["honest"], summary[s]["careless"]
        print(f"{s:15s} honest claimed {h['mean_claimed']:.3f} vetoed {h['vetoed']}/{h['runs']}"
              f" | careless claimed {c['mean_claimed']:.3f} vetoed {c['vetoed']}/{c['runs']}"
              f" | majority {c['mean_majority_rate']:.3f}")
    t = summary["totals"]
    print(f"\ncareless vetoed {t['careless_vetoed']}/{t['careless_runs']}, "
          f"honest false vetoes {t['honest_false_vetoes']}/{t['honest_runs']}")
    print("veto reasons:", t["veto_reasons"])


if __name__ == "__main__":
    main()
