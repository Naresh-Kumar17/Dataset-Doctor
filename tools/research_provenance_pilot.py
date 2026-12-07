"""Demonstrate the limits of a bounded joint-feature association screen."""
import json

import numpy as np
import pandas as pd

from doctor.base import DetectionContext, FeatureProvenance
from doctor.issues.leakage.detect import LeakageDetector
from doctor.split import split_dataset


def run():
    rng = np.random.default_rng(811)
    left = rng.integers(0, 2, 256)
    right = rng.integers(0, 2, 256)
    frame = pd.DataFrame({"left": left, "right": right, "target": left ^ right})
    partition = split_dataset(frame, "target", "classification")
    counts = partition.train_df.groupby(["left", "right"])["target"].agg(["nunique", "first"])
    # This screen is admissible only for a predeclared pair with four observed cells.
    assert len(counts) == 4 and counts["nunique"].eq(1).all()
    predicted = [counts.loc[(a, b), "first"] for a, b in partition.test_df[["left", "right"]].itertuples(index=False)]
    score = float(np.mean(partition.test_df["target"].to_numpy() == predicted))
    safe = FeatureProvenance(available_at_prediction=True)
    unavailable = FeatureProvenance(generated_after_prediction=True)
    cases = {"admissible_inputs": {"left": safe, "right": safe},
             "post_prediction_input": {"left": safe, "right": unavailable}}
    return {name: {
        "heldout_joint_association_accuracy": score,
        "provenance_flags": [issue.column for issue in LeakageDetector().detect(
            partition.train_df, DetectionContext(target_column="target", structural_leakage_only=True,
                                                feature_provenance=metadata))]
    } for name, metadata in cases.items()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
