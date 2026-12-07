"""Reconstruct the exact corrupted-synthetic pilot and archive fold evidence."""
import argparse
import json
from pathlib import Path

import numpy as np

from doctor.research import dataset_fingerprint
from doctor.research_evaluation import DEPTHS, POLICIES, ResearchConfig, development_folds, fit_and_score, split_input
from tools.research_pilot import cases


def run(output):
    name, frame, task, _ = next(item for item in cases() if item[0] == "synthetic_corrupted")
    config = ResearchConfig("target", task, seed=17)
    split = split_input(frame, config)
    train, test = split.train_df, split.test_df
    results = []
    for arm in POLICIES:
        candidates = []
        for depth in DEPTHS:
            outcomes = [fit_and_score(train.iloc[fit], train.iloc[val], config, arm, depth, [], phase="inner")
                        for fit, val in development_folds(train, config)]
            scores = [outcome["score"] for outcome in outcomes]
            candidates.append({"depth": depth, "scores": scores, "mean": float(np.mean(scores)),
                               "decisions": [outcome["decisions"] for outcome in outcomes]})
        selected = max(candidates, key=lambda item: item["mean"])
        outcome = fit_and_score(train, test, config, arm, selected["depth"], [], phase="final")
        results.append({"arm": arm, "candidates": candidates, "selected": selected["depth"], "outer": outcome})
    stats = {}
    for label, subset in [("development", train), ("outer", test)]:
        observed = subset.signal.dropna()
        stats[label] = {"missing": int(subset.signal.isna().sum()), "rows": len(subset),
                        "observed_mean": observed.mean(), "observed_std": observed.std(),
                        "mean_fill_std": subset.signal.fillna(train.signal.mean()).std(),
                        "median_fill_std": subset.signal.fillna(train.signal.median()).std(),
                        "target_rate_by_missingness": subset.groupby(subset.signal.isna()).target.mean().tolist()}
    output.write_text(json.dumps({"case": name, "seed": 17, "fingerprint": dataset_fingerprint(frame),
                                  "train": split.train_indices, "outer": split.test_indices, "stats": stats,
                                  "development_mean": train.signal.mean(), "development_median": train.signal.median(),
                                  "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
