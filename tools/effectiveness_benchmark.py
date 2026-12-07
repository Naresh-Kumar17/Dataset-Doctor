"""Bounded offline development benchmark, with retrospective outer outcomes only."""
import argparse
import csv
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_wine

from doctor.research import _score_frozen, dataset_fingerprint
from doctor.research_evaluation import POLICIES, ResearchConfig, prepare_input, select_policy, split_input

SEEDS = (17, 41)
ARMS = (*POLICIES, "fixed")
FAMILIES = ("forest", "linear")


def cases():
    rng = np.random.default_rng(728)
    x, z = rng.normal(size=(2, 320))
    y = (x * z + 0.7 * x + rng.normal(scale=0.55, size=len(x)) > 0.85).astype(int)
    binary = pd.DataFrame({"signal": x, "context": z, "category": np.where(z > 0, "upper", "lower"), "target": y})
    for mechanism, severity, feature in (("clean", 0, "signal"), ("MCAR", 0.35, "signal"),
                                         ("MAR", 0.18, "context"), ("MNAR", 0.30, "signal")):
        yield f"nonlinear_{mechanism.lower()}", "nonlinear_binary", binary, "classification", mechanism, severity, feature, "synthetic v1", "generated locally"
    wine = load_wine(as_frame=True).frame
    yield "wine_mar", "uci_wine", wine, "classification", "MAR", 0.22, wine.columns[0], "scikit-learn " + version("scikit-learn"), "UCI CC BY 4.0"
    diabetes = load_diabetes(as_frame=True).frame
    yield "diabetes_mcar", "efron_diabetes", diabetes, "regression", "MCAR", 0.18, "bmi", "scikit-learn " + version("scikit-learn"), "upstream data license not verified; no source rows redistributed"
    x, z = rng.normal(size=(2, 280))
    x[::35] *= 8
    regression = pd.DataFrame({"signal": x, "context": z, "target": 3*x + 2*np.sin(z) + rng.normal(size=len(x))})
    yield "rare_regression_mnar", "rare_regression", regression, "regression", "MNAR", 0.33, "signal", "synthetic v1", "generated locally"


def corrupt(frame, mechanism, severity, feature, seed):
    data = frame.copy()
    rng = np.random.default_rng(seed + 1601)
    high = np.zeros(len(frame), dtype=bool)
    if mechanism == "MAR":
        driver = frame.drop(columns=[feature, "target"]).select_dtypes(include="number").iloc[:, 0]
        high = driver > driver.median()
    elif mechanism == "MNAR":
        high = frame[feature] > frame[feature].median()
    probability = severity if mechanism in ("clean", "MCAR") else severity * np.where(high, 1.7, 0.3)
    mask = rng.random(len(frame)) < probability
    data.loc[mask, feature] = np.nan
    return data, mask


def execute(output):
    results, registry = [], []
    with (output / "DEVELOPMENT_RAW.jsonl").open("w", encoding="utf-8") as raw:
        for name, family, source, task, mechanism, severity, feature, source_version, license_note in cases():
            for seed in SEEDS:
                data, mask = corrupt(source, mechanism, severity, feature, seed)
                config = ResearchConfig("target", task, seed)
                data = prepare_input(data, config)
                part = split_input(data, config)
                registry.append({"dataset": name, "family": family, "source_version": source_version,
                                 "license_note": license_note, "task": task, "rows": len(data), "seed": seed,
                                 "mechanism": mechanism, "nominal_severity": severity, "masked_column": feature,
                                 "masked_count": int(mask.sum()), "sample_sha256": dataset_fingerprint(data),
                                 "source_sha256": dataset_fingerprint(source)})
                for estimator in FAMILIES:
                    policies = ARMS if estimator == "forest" else tuple(arm for arm in ARMS if arm != "native")
                    config = replace(config, policies=policies, estimator=estimator, selector="guarded")
                    start = perf_counter()
                    selected = select_policy(part.train_df, config)
                    selection_time = perf_counter() - start
                    choices = {arm: max((row for row in selected["candidates"] if row["policy"] == arm),
                                        key=lambda row: row["mean"]) for arm in policies}
                    choices["max_mean"] = max(selected["candidates"], key=lambda row: row["mean"])
                    choices["guarded"] = selected["chosen"]
                    record = {"config": config.to_dict(), "outer_train": part.train_indices,
                              "outer_test": part.test_indices}
                    outcomes = {}
                    for arm, chosen in choices.items():
                        key = (chosen["policy"], chosen["depth"])
                        if key not in outcomes:
                            outcome, _ = _score_frozen(data, {**record, "selection": {"chosen": chosen}})
                            outcomes[key] = outcome
                    repeat, _ = _score_frozen(data, {**record, "selection": {"chosen": selected["chosen"]}})
                    conv = outcomes[(choices["conventional"]["policy"], choices["conventional"]["depth"])]["score"]
                    fallback = selected["selection_evidence"]["baseline"]
                    fallback_score = outcomes[(fallback["policy"], fallback["depth"])]["score"]
                    for arm, chosen in choices.items():
                        outcome = outcomes[(chosen["policy"], chosen["depth"])]
                        score = outcome["score"]
                        gain = score - conv if task == "classification" else conv - score
                        gain_vs_fallback = score - fallback_score if task == "classification" else fallback_score - score
                        threshold = 0.02 if task == "classification" else abs(conv) * 0.02
                        results.append({"dataset": name, "family": family, "seed": seed, "estimator": estimator,
                                        "arm": arm, "chosen": chosen["policy"], "depth_or_linear_grid": chosen["depth"],
                                        "metric": outcome["metric"], "score": score, "gain_vs_conventional": gain,
                                        "gain_vs_fallback": gain_vs_fallback, "conventional_score": conv,
                                        "relative_gain_vs_conventional": gain / abs(conv) if conv else "",
                                        "harmful_vs_conventional": gain < -threshold, "beneficial_vs_conventional": gain > threshold,
                                        "unnecessary_on_clean": mechanism == "clean" and chosen["policy"] != fallback["policy"]
                                        and gain_vs_fallback <= threshold,
                                        "abstained": selected["selection_evidence"]["abstained"] if arm == "guarded" else "",
                                        "repeat_exact": repeat == outcome if arm == "guarded" else "",
                                        "full_grid_seconds": selection_time})
                    raw.write(json.dumps({"dataset": name, "seed": seed, "estimator": estimator,
                                          **record, "selection": selected, "choices": choices,
                                          "outcomes": list(outcomes.values())}, allow_nan=False) + "\n")
    for filename, entries in (("DATASET_REGISTRY.csv", registry), ("DEVELOPMENT_BENCHMARK_RESULTS.csv", results)):
        with (output / filename).open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    execute(parser.parse_args().output)
