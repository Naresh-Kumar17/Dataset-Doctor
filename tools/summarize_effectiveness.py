"""Reduce archived development trials without treating split seeds as independent."""
import csv
import json
from pathlib import Path
from statistics import mean

import pandas as pd

from tools.research_pilot import cases


def analyze(root):
    trials = pd.read_csv(root / "DEVELOPMENT_BENCHMARK_RESULTS.csv")
    guard = trials.query("arm == 'guarded'")
    arm_stats = []
    for (estimator, arm), rows in trials.groupby(["estimator", "arm"]):
        family_means = rows.groupby("family").relative_gain_vs_conventional.mean()
        paired = rows.groupby(["dataset", "estimator"], sort=False)
        stability = mean(len(group[["chosen", "depth_or_linear_grid"]].drop_duplicates()) == 1
                         for _, group in paired)
        arm_stats.append({"estimator": estimator, "arm": arm, "trials": len(rows),
                          "harm": int(rows.harmful_vs_conventional.sum()),
                          "benefit": int(rows.beneficial_vs_conventional.sum()),
                          "unnecessary_clean": int(rows.unnecessary_on_clean.sum()),
                          "identical_choices_both_seeds": stability,
                          "family_equal_mean_relative_gain": float(family_means.mean())})

    grouped = trials.groupby(["dataset", "seed", "estimator", "metric"], sort=False)
    paired = []
    for (dataset, seed, estimator, metric), rows in grouped:
        current = rows.set_index("arm")
        reference, candidate = current.loc["max_mean"], current.loc["guarded"]
        objective = 1 if metric == "balanced_accuracy" else -1
        best = max(objective * rows.score)
        paired.append({"dataset": dataset, "estimator": estimator, "metric": metric, "seed": int(seed),
                       "guard_gain_vs_max_mean": float(objective * (candidate.score - reference.score)),
                       "guard_regret": float(best - objective * candidate.score),
                       "max_mean_regret": float(best - objective * reference.score)})

    provenance = pd.read_csv(root / "PROVENANCE_BENCHMARK_RESULTS.csv")
    diagnostic = []
    for method, rows in provenance.groupby("assessment"):
        truth = rows.true_leakage
        flag = rows.decision == "flag"
        positive, negative = int(truth.sum()), int((~truth).sum())
        tp, fp = int((truth & flag).sum()), int((~truth & flag).sum())
        diagnostic.append({"method": method, "tp": tp, "fp": fp,
                           "unflagged_positive": positive - tp, "abstentions": int(rows.abstained.sum()),
                           "precision": tp / (tp + fp), "recall": tp / positive,
                           "false_positive_rate": fp / negative, "false_negative_or_abstain_rate": (positive - tp) / positive})

    audit = json.loads((root / "PILOT_FAILURE_RAW.json").read_text(encoding="utf-8"))
    case = next(value for value in cases() if value[0] == "synthetic_corrupted")[1].loc[audit["outer"]]
    pilot = {}
    for arm in audit["results"]:
        correct = case.target.to_numpy() == arm["outer"]["predictions"]
        missing = case.signal.isna().to_numpy()
        pilot[arm["arm"]] = {"correct_missing": int(correct[missing].sum()),
                             "correct_observed": int(correct[~missing].sum())}
    return {"arms": arm_stats, "paired": paired, "provenance": diagnostic, "original_pilot_correct_counts": pilot,
            "guard_abstentions": int(guard.abstained.eq(True).sum()),
            "exact_repeats": int(guard.repeat_exact.eq(True).sum())}


if __name__ == "__main__":
    root = Path("docs/effectiveness")
    evidence = analyze(root)
    (root / "DEVELOPMENT_ANALYSIS_RAW.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
