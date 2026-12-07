"""Independent execution for a predeclared paired treatment experiment."""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from math import log, sqrt
from statistics import mean, stdev
import subprocess

from scipy.stats import t

from doctor.loader import load_csv
from doctor.research import _score_frozen, dataset_fingerprint, runtime_versions
from doctor.research_evaluation import ResearchConfig, prepare_input, select_policy, split_input


def run_dataset(frame, row, plan):
    scores = []
    for seed in plan["seeds"]:
        base = "native" if row["estimator"] == "forest" else "conventional"
        policies = [base, "conventional", "rule", "doctor", "fixed"]
        config = ResearchConfig(row["target"], "classification", seed, group=row.get("group") or None,
                                time=row.get("time") or None, policies=tuple(dict.fromkeys(policies)),
                                estimator=row["estimator"], selector="guarded")
        frame = prepare_input(frame, config)
        split = split_input(frame, config)
        selection = select_policy(split.train_df, config)
        conventional = max((item for item in selection["candidates"] if item["policy"] == "conventional"),
                           key=lambda item: item["mean"])
        chosen = {"guarded": selection["chosen"], "estimator_aware": selection["selection_evidence"]["baseline"],
                  "conventional": conventional, "highest_mean": max(selection["candidates"], key=lambda item: item["mean"])}
        outcome = {}
        for arm, choice in chosen.items():
            record = {"config": config.to_dict(), "outer_train": split.train_indices, "outer_test": split.test_indices,
                      "selection": {"chosen": choice}}
            score, trace = _score_frozen(frame, record)
            assert all(set(stage["rows"]).isdisjoint(split.test_indices) for stage in (*selection["trace"], *trace))
            outcome[arm] = score
        scores.append({"seed": seed, "outer_train": split.train_indices, "outer_test": split.test_indices,
                       "selection": selection, "outcome": outcome})
    return scores


def verify(path):
    checksum = path.with_name("RESEARCH_CONFIG_SHA256.txt").read_text().split()[0]
    if sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("Frozen configuration hash differs.")
    plan = json.loads(path.read_text(encoding="utf-8"))
    if runtime_versions() != plan["runtime"] or os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise ValueError("Use the frozen dependency and thread configuration.")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for name, digest in plan["source_files"].items():
        if sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"Frozen source differs: {name}")
    if subprocess.run(["git", "merge-base", "--is-ancestor", plan["source_commit"], head]).returncode:
        raise ValueError("The checkout does not descend from the frozen source commit.")
    return plan


def run(config_path, registry, output):
    plan = verify(config_path)
    with registry.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not 2 <= len(rows) <= plan["max_families"] or len({row["family"] for row in rows}) != len(rows):
        raise ValueError("Register two or more independent, distinct families within the frozen cap.")
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Dataset fingerprints must be distinct.")
    if any(row["independence_attested"] != "yes" or row["estimator"] not in {"forest", "linear"}
           or not all(row.get(key) for key in ("family", "path", "sha256", "target", "source", "license", "version"))
           for row in rows):
        raise ValueError("Each family needs source, license, version, fingerprint and independence attestation.")
    with output.open("x", encoding="utf-8") as stream:
        def emit(item):
            stream.write(json.dumps(item, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

        emit({"type": "study", "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
              "registry_sha256": sha256(registry.read_bytes()).hexdigest(),
              "registered_families": [row["family"] for row in rows]})
        for row in rows:
            family = row["family"]
            emit({"type": "attempt", "family": family})
            try:
                if row["sha256"] in plan["excluded_fingerprints"]:
                    raise ValueError("Previously used dataset fingerprint.")
                frame, _ = load_csv(row["path"], max_size=4 * 1024 * 1024)
                if dataset_fingerprint(frame) != row["sha256"]:
                    raise ValueError("Dataset fingerprint mismatch.")
                if not 100 <= len(frame) <= 1000 or not 2 <= frame.shape[1] <= 25:
                    raise ValueError("Dataset exceeds or misses frozen dimensions.")
                scores = run_dataset(frame, row, plan)
                emit({"type": "result", "family": family, "estimator": row["estimator"], "scores": scores})
            except Exception as exc:
                emit({"type": "failure", "family": family, "error_type": type(exc).__name__, "reason": str(exc)})


def summarize(path):
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    values = []
    for event in events:
        if event["type"] != "result":
            continue
        differences, harms = [], []
        for item in event["scores"]:
            scores = {arm: outcome["score"] for arm, outcome in item["outcome"].items()}
            guard, baseline, conventional = (scores[arm] for arm in ("guarded", "estimator_aware", "conventional"))
            differences.append(guard - baseline)
            harms.append(int(guard < conventional - .02) - int(baseline < conventional - .02))
        values.append({"family": event["family"], "score_difference": mean(differences),
                       "harm_difference": mean(harms)})
    registered = events[0]["registered_families"]
    incomplete = sorted(set(registered) - {row["family"] for row in values})
    report = {"families": values, "incomplete_families": incomplete, "decision": "inconclusive"}
    if len(values) >= 2 and not incomplete:
        for field in ("score_difference", "harm_difference"):
            sample = [row[field] for row in values]
            spread = stdev(sample)
            width = (t.ppf(.975, len(sample) - 1) * spread / sqrt(len(sample))
                     if spread else sqrt(2 * log(40) / len(sample)))
            report[field] = {"mean": mean(sample), "half_width": width,
                             "interval": [mean(sample) - width, mean(sample) + width]}
        harm, score = report["harm_difference"], report["score_difference"]
        if harm["half_width"] <= .10 and score["half_width"] <= .02:
            report["decision"] = ("supports_joint_claim" if harm["interval"][1] < 0
                                  and score["interval"][0] > -.01 else "joint_claim_not_supported")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("fingerprint")
    check.add_argument("dataset")
    execute = commands.add_parser("run")
    for name in ("config", "registry", "output"):
        execute.add_argument(name, type=Path)
    execute.add_argument("--execute-confirmatory", action="store_true", required=True)
    analyze = commands.add_parser("summarize")
    analyze.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.action == "fingerprint":
        print(dataset_fingerprint(load_csv(args.dataset)[0]))
    elif args.action == "run":
        run(args.config, args.registry, args.output)
    else:
        print(json.dumps(summarize(args.results), indent=2))
