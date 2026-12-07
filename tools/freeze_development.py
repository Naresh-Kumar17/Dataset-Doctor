"""Challenge guarded selection using archived development rows and time a matched subset."""
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from doctor.research_evaluation import ResearchConfig, prepare_input, select_policy, split_input
from tools.effectiveness_benchmark import ARMS, cases, corrupt

ROOT = Path("docs/effectiveness")
OUT = Path("docs/freeze")


def run():
    with (ROOT / "DEVELOPMENT_BENCHMARK_RESULTS.csv").open(newline="", encoding="utf-8") as stream:
        prior = list(csv.DictReader(stream))
    timing = []
    for name, _, source, task, mechanism, severity, feature, *_ in cases():
        if name not in {"nonlinear_mnar", "wine_mar", "diabetes_mcar"}:
            continue
        data, _ = corrupt(source, mechanism, severity, feature, 17)
        for estimator in ("forest", "linear"):
            base = "native" if estimator == "forest" else "conventional"
            policies = ARMS if estimator == "forest" else tuple(policy for policy in ARMS if policy != "native")
            config = ResearchConfig("target", task, 17, policies=policies, estimator=estimator)
            train = split_input(prepare_input(data, config), config).train_df
            for label, target in [("estimator_aware", replace(config, policies=(base,))),
                                  ("guarded", replace(config, selector="guarded"))]:
                start = perf_counter()
                result = select_policy(train, target)
                timing.append({"dataset": name, "estimator": estimator, "seed": 17, "arm": label,
                               "seconds": perf_counter() - start,
                               "fits": len(result["candidates"]) * len(result["folds"])})
    rows = []
    for row in prior:
        arm = row["arm"]
        if arm not in {"native", "conventional", "rule", "max_mean", "guarded"}:
            continue
        rows.append({k: v for k, v in row.items() if k not in {"full_grid_seconds"}})
        if (arm, row["estimator"]) in {("native", "forest"), ("conventional", "linear")}:
            rows.append({**rows[-1], "arm": "estimator_aware", "abstained": "structural_fallback"})
    for name, values in [("SIMPLE_BASELINE_RESULTS.csv", rows), ("TIMING_RAW.csv", timing)]:
        with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, values[0].keys())
            writer.writeheader()
            writer.writerows(values)


if __name__ == "__main__":
    run()
