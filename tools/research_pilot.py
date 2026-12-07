"""Small predeclared offline benchmark. Run with python -m tools.research_pilot OUTPUT."""
from dataclasses import replace
from pathlib import Path
import argparse
import csv
import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes

from doctor.base import DetectionContext
from doctor.issues.nulls.detect import NullDetector
from doctor.research import _score_frozen
from doctor.research_evaluation import POLICIES, ResearchConfig, prepare_input, select_policy, split_input


def cases():
    rng = np.random.default_rng(182)
    value = rng.normal(size=220)
    synthetic = pd.DataFrame({"signal": value, "noise": rng.normal(size=220),
                              "target": (value + 0.4 * rng.normal(size=220) > 0).astype(int)})
    cancer = load_breast_cancer(as_frame=True).frame
    diabetes = load_diabetes(as_frame=True).frame
    for name, frame, task, defect in (
        ("synthetic_clean", synthetic, "classification", False),
        ("synthetic_corrupted", synthetic, "classification", True),
        ("breast_cancer", cancer, "classification", True),
        ("diabetes", diabetes, "regression", True),
    ):
        frame = frame.copy()
        if defect:
            frame.loc[rng.random(len(frame)) < 0.28, frame.columns[0]] = np.nan
        yield name, frame, task, {frame.columns[0]} if defect else set()


def run(destination):
    rows = []
    for name, source, task, planted in cases():
        base = ResearchConfig("target", task, seed=17)
        frame = prepare_input(source, base)
        partition = split_input(frame, base)
        development = partition.train_df
        findings = NullDetector().detect(development, DetectionContext(target_column="target", task_type=task))
        detected = {issue.column for issue in findings if issue.evidence.get("nan_count", 0) > 0}
        # Freeze all policies before any outer evaluation. Every arm gets the same depth grid.
        selections = {}
        for policy in POLICIES:
            tracemalloc.start()
            start = time.perf_counter()
            config = replace(base, policies=(policy,))
            selection = select_policy(development, config)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            selections[policy] = (config, selection, time.perf_counter() - start, peak)
        best_dev = max(item[1]["chosen"]["mean"] for item in selections.values())
        current = []
        for policy, (config, selection, seconds, peak) in selections.items():
            record = {"config": config.to_dict(), "outer_train": partition.train_indices,
                      "outer_test": partition.test_indices, "selection": selection}
            start = time.perf_counter()
            result, _ = _score_frozen(frame, record)
            score_seconds = time.perf_counter() - start
            repeated, _ = _score_frozen(frame, record)
            current.append({
                "dataset": name, "seed": base.seed, "policy": policy, "metric": result["metric"],
                "outer_score": result["score"], "inner_objective": selection["chosen"]["mean"],
                "inner_gap_to_best_arm": best_dev - selection["chosen"]["mean"],
                "depth": selection["chosen"]["depth"], "outer_rows": len(partition.test_indices),
                "detection_tp": len(planted & detected), "detection_fp": len(detected - planted),
                "detection_fn": len(planted - detected),
                "no_treatment_selected": (not result["decisions"]) if policy in ("doctor", "rule") else "",
                "selection_seconds": seconds, "outer_seconds": score_seconds,
                "selection_peak_traced_bytes": peak, "same_environment_repeat_equal": result == repeated,
            })
        native = current[0]["outer_score"]
        for row in current:
            delta = row["outer_score"] - native
            row["benefit_vs_native"] = delta if task == "classification" else -delta
            row["hurt_vs_native"] = row["benefit_vs_native"] < -1e-12
        rows.extend(current)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
