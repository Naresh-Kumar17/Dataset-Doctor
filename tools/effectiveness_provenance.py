"""Paired availability scenarios under a bounded association screen."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from doctor.base import DetectionContext, FeatureProvenance
from doctor.issues.leakage.detect import LeakageDetector
from doctor.split import split_dataset


def run(path):
    rng = np.random.default_rng(871)
    target = rng.integers(0, 2, 256)
    key = rng.integers(0, 2, 256)
    pairs = {
        "exact": pd.DataFrame({"feature": target, "target": target}),
        "xor": pd.DataFrame({"key": key, "feature": target ^ key, "target": target}),
        "unrelated": pd.DataFrame({"feature": rng.normal(size=256), "target": target}),
    }
    available = {"available_at_prediction": True}
    unavailable = {"available_at_prediction": False}
    cases = [
        ("pre_event_exact", "exact", False, available), ("post_outcome", "exact", True, unavailable),
        ("future_measure", "exact", True, {"collection_timestamp": "2024-02-01", "prediction_timestamp": "2024-01-01"}),
        ("outcome_derived", "exact", True, {"derived_from_outcome": True}),
        ("pre_event_group_role", "unrelated", False, {"entity_identifier": True}),
        ("nonlinear_valid", "xor", False, available), ("nonlinear_invalid", "xor", True, unavailable),
        ("unknown_valid", "xor", False, {}), ("unknown_invalid", "xor", True, {}),
        ("false_availability_declaration", "exact", True, available),
        ("false_unavailability_declaration", "exact", False, unavailable),
        ("unknown_unrelated", "unrelated", False, {}),
    ]
    results = []
    for name, relationship, truth, supplied in cases:
        frame = pairs[relationship]
        split = split_dataset(frame, "target", "classification", random_seed=19)
        detected = any(issue.column == "feature" for issue in LeakageDetector().detect(
            split.train_df, DetectionContext(target_column="target", structural_leakage_only=True)))
        if relationship == "xor":
            lookup = split.train_df.groupby(["key", "feature"])["target"].agg(["nunique", "first"])
            predicted = [lookup.loc[(a, b), "first"] for a, b in split.test_df[["key", "feature"]].itertuples(index=False)]
            detected = len(lookup) == 4 and lookup["nunique"].eq(1).all() and np.mean(predicted == split.test_df.target) >= 0.95
        declaration = FeatureProvenance(**supplied)
        evidence = "flag" if declaration.unavailable() else (
            "clear" if declaration.available_at_prediction is True else "abstain")
        # Conflict with an explicit availability claim remains unresolved and goes to review.
        combined = "flag" if evidence == "flag" else (
            "abstain" if detected or evidence == "abstain" else "clear")
        outcomes = {"statistical": "flag" if detected else "clear",
                    "provenance": evidence, "combined": combined}
        results.extend({"scenario": name, "relationship": relationship, "true_leakage": truth,
                        "assessment": method, "decision": decision,
                        "abstained": decision == "abstain"} for method, decision in outcomes.items())
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
