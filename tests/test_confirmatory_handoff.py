"""Smoke-test the handoff on synthetic data without invoking its confirmatory runner."""
import numpy as np
import pandas as pd

from tools.confirmatory_handoff import run_dataset


def test_handoff_applies_same_outer_partition_to_all_arms():
    rng = np.random.default_rng(1603)
    x, noise = rng.normal(size=(2, 108))
    data = pd.DataFrame({"x": x, "z": noise, "target": (x + .4 * noise > 0).astype(int)})
    data.loc[::9, "x"] = np.nan
    result = run_dataset(data, {"target": "target", "estimator": "linear"}, {"seeds": [19]})[0]
    assert set(result["outcome"]) == {"guarded", "estimator_aware", "conventional", "highest_mean"}
    assert set(result["outer_train"]).isdisjoint(result["outer_test"])
    assert all(len(item["predictions"]) == len(result["outer_test"]) for item in result["outcome"].values())
