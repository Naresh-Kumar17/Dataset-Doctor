"""Predeclared stability guard for paired development-fold scores."""
from math import ceil
from statistics import mean, pstdev


def guarded_choice(candidates, task):
    """Choose at most one treatment using only aligned development scores."""
    baseline_policy = "native" if any(row["policy"] == "native" for row in candidates) else "conventional"
    baseline = max((row for row in candidates if row["policy"] == baseline_policy),
                   key=lambda row: row["mean"])
    margin = 0.02 if task == "classification" else abs(baseline["mean"]) * 0.02
    evidence = []
    eligible = []
    for candidate in candidates:
        if candidate["policy"] == baseline_policy:
            continue
        deltas = [left - right for left, right in zip(candidate["scores"], baseline["scores"], strict=True)]
        wins = sum(delta > 0 for delta in deltas)
        passes = mean(deltas) > margin and wins >= ceil(0.8 * len(deltas)) and min(deltas) >= -margin
        evidence.append({"policy": candidate["policy"], "depth": candidate["depth"], "deltas": deltas,
                         "wins": wins, "dispersion": pstdev(deltas), "eligible": passes})
        if passes:
            eligible.append(candidate)
    # Within each policy, preserve grid order for equal scores.
    complexity = {"native": 0, "conventional": 1, "fixed": 1, "rule": 2, "doctor": 3}
    chosen = max(eligible, key=lambda row: (row["mean"], -complexity[row["policy"]])) if eligible else baseline
    return chosen, {"baseline": baseline, "practical_margin": margin, "abstained": not eligible,
                    "comparisons": evidence}
