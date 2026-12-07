"""
Dataset Doctor: Standalone Script & Experiment Export Engine (Phase 19).
Exports standalone Python reproduction scripts with hardcoded learned parameters
and zero reliance on the `doctor` package.
"""
from pathlib import Path
from typing import Any, Optional

from doctor.manifest import ExperimentManifest


def export_standalone_script(
    pipeline: Any,
    manifest: Optional[ExperimentManifest] = None,
    raw_csv_path: str = "dataset.csv",
    train_csv_out: str = "train_clean.csv",
    test_csv_out: Optional[str] = None,
    target_column: Optional[str] = "target",
    *,
    partitioned: Optional[bool] = None,
) -> str:
    """
    Generate a cleaner or a partitioned cleaning replay artifact.

    A custom single output retains the cleaning-only calling convention.
    The default output names and a supplied manifest select partitioned replay.
    """
    if partitioned is None:
        partitioned = manifest is not None or test_csv_out is not None or train_csv_out == "train_clean.csv"
    raw_csv_path_clean = str(raw_csv_path).replace("\\", "/")
    train_csv_out_clean = str(train_csv_out).replace("\\", "/")
    test_csv_out_clean = str(test_csv_out or "test_clean.csv").replace("\\", "/")
    if pipeline is None:
        from doctor.pipeline import RemediationPipeline

        pipeline = RemediationPipeline()
    pipeline_code = pipeline.export_reproduce_code().split('\nif __name__ == "__main__":', 1)[0]
    recorded = manifest.split_provenance if manifest else None
    target = recorded.target_column if recorded else target_column

    manifest_metadata = ""
    if manifest:
        manifest_metadata = f"""
# =====================================================================
# EXPERIMENT MANIFEST & CRYPTOGRAPHIC PROVENANCE
# Manifest Version:    {manifest.manifest_version}
# Raw Dataset SHA-256: {manifest.raw_dataset_hash}
# Clean Train SHA-256: {manifest.clean_train_hash}
# Clean Test SHA-256:  {manifest.clean_test_hash}
# Target Column:       {manifest.split_provenance.target_column!r}
# Train Rows:          {manifest.split_provenance.train_rows}
# Test Rows:           {manifest.split_provenance.test_rows}
# =====================================================================
"""

    script = f'''"""
Standalone Dataset Doctor Reproduction Script.
Generated from the recorded cleaning configuration.
Zero external doctor package dependencies required.
"""
import sys
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

{manifest_metadata}

{pipeline_code}


def compute_sha256(df: pd.DataFrame) -> str:
    """Computes exact SHA-256 hash of DataFrame."""
    return hashlib.sha256(df.to_csv(index=True).encode("utf-8")).hexdigest()


def main():
    print("Dataset Doctor: Executing Standalone Reproduction...")
    raw_path = {raw_csv_path_clean!r}
    
    try:
        raw_df = pd.read_csv(raw_path, keep_default_na=False)
    except Exception as e:
        print(f"Error loading {{raw_path}}: {{e}}")
        sys.exit(1)

    print(f"Loaded raw dataset: {{len(raw_df)}} rows x {{len(raw_df.columns)}} columns")
    if not {partitioned!r}:
        clean_dataset(raw_df, is_test=False).to_csv({train_csv_out_clean!r}, index=False)
        return

    target = {target!r}
    train_positions = {(recorded.train_positions if recorded else None)!r}
    test_positions = {(recorded.test_positions if recorded else None)!r}
    expected_hash = {(manifest.raw_dataset_hash if manifest else None)!r}
    if expected_hash:
        if compute_sha256(raw_df) != expected_hash:
            raise ValueError("Input CSV does not match the recorded dataset fingerprint.")
        if not train_positions or not test_positions or set(train_positions) & set(test_positions):
            raise ValueError("Manifest does not contain disjoint recorded partitions.")
        train, test = raw_df.iloc[train_positions], raw_df.iloc[test_positions]
    else:
        if {bool(pipeline.steps)!r}:
            raise ValueError("Partitioned cleaning of a fitted pipeline requires its original split manifest.")
        labeled = raw_df.loc[raw_df[target].notna() & raw_df[target].ne("")]
        counts = labeled[target].value_counts()
        labels = labeled[target] if 1 < len(counts) <= 10 and counts.min() >= 2 else None
        train, test = train_test_split(labeled, random_state=42, test_size=0.2, stratify=labels)
    clean_train = clean_dataset(train, is_test=False)
    clean_test = clean_dataset(test, is_test=True)
    if target not in clean_test or not clean_test[target].equals(test[target]):
        raise ValueError("Cleaning changed held-out targets or row identities.")
    clean_train.to_csv({train_csv_out_clean!r}, index=False)
    clean_test.to_csv({test_csv_out_clean!r}, index=False)


if __name__ == "__main__":
    main()
'''
    return script



def _runtime_versions():
    from importlib.metadata import version
    import platform

    return {"python": platform.python_version(), **{
        name: version(name) for name in ("pandas", "numpy", "scikit-learn", "scipy", "imbalanced-learn", "chardet")
    }}


def _run_experiment(raw, spec):
    from doctor.base import Decision
    from doctor.evaluate import evaluate_split
    from doctor.manifest import compute_dataframe_hash
    from doctor.pipeline import fit_evaluation_remediation

    if compute_dataframe_hash(raw) != spec["dataset_sha256"]:
        raise ValueError("Input dataset fingerprint does not match the experiment.")
    training = spec["train_positions"]
    testing = spec["test_positions"]
    positions = training + testing
    if (not training or not testing or len(set(positions)) != len(positions)
            or any(type(position) is not int or not 0 <= position < len(raw) for position in positions)):
        raise ValueError("Experiment row identities must be unique, valid and disjoint.")
    train, test = raw.iloc[training], raw.iloc[testing]
    decisions = [Decision(**item) for item in spec["decisions"]]
    config = spec["split_config"]
    group, time = config["group_column"], config["time_column"]
    target = spec["target"]
    if spec["model"] != _model_configuration(spec["fast"]):
        raise ValueError("Unsupported experiment model configuration.")
    result = evaluate_split(
        train, test, target, spec["task_type"], fast=spec["fast"], random_seed=config["random_state"],
        group_column=group, time_column=time, remediation_decisions=decisions, record_predictions=True,
    )
    clean_train, clean_test = fit_evaluation_remediation(train, test, target, decisions, split_column=group or time)
    outcome = {
        "train_sha256": compute_dataframe_hash(clean_train),
        "test_sha256": compute_dataframe_hash(clean_test),
        "test_scores": result.test_scores,
        "train_cv_mean": result.train_cv_mean,
        "train_cv_std": result.train_cv_std,
        "test_predictions": result.test_predictions,
    }
    return clean_train, clean_test, outcome


def _model_configuration(fast):
    return {"family": "RandomForest", "n_estimators": 50 if fast else 200,
            "max_categories": 50 if fast else 100, "cv_folds": 5}


def build_experiment(raw, split, config, decisions, *, fast=False):
    """Create a replay specification for the core fixed-model evaluator."""
    from dataclasses import asdict
    from doctor.manifest import compute_dataframe_hash

    if not raw.index.is_unique:
        raise ValueError("Experiment export requires unique original row IDs.")
    spec = {
        "format": "dataset-doctor-experiment-v1",
        "dataset_sha256": compute_dataframe_hash(raw),
        "target": split.target_column,
        "task_type": split.task_type,
        "split_config": asdict(config),
        "train_positions": raw.index.get_indexer(split.train_df.index).tolist(),
        "test_positions": raw.index.get_indexer(split.test_df.index).tolist(),
        "decisions": [asdict(decision) for decision in decisions],
        "fast": fast,
        "model": _model_configuration(fast),
        "runtime": _runtime_versions(),
    }
    _, _, spec["expected"] = _run_experiment(raw, spec)
    return spec


def replay_experiment(raw, spec, output_directory):
    """Verify an experiment before writing separate partition outputs."""
    import json

    if spec.get("format") != "dataset-doctor-experiment-v1" or spec.get("runtime") != _runtime_versions():
        raise ValueError("Experiment format or dependency versions differ from the recorded run.")
    train, test, actual = _run_experiment(raw, spec)
    if actual != spec["expected"]:
        raise ValueError("Replayed transformations, predictions or metrics differ from the recorded run.")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    train.to_csv(output / "train_clean.csv")
    test.to_csv(output / "test_clean.csv")
    (output / "evaluation.json").write_text(json.dumps(actual, indent=2), encoding="utf-8")


def main():
    import argparse
    import json
    from doctor.loader import load_csv

    parser = argparse.ArgumentParser(description="Replay a recorded Dataset Doctor experiment.")
    parser.add_argument("experiment", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw, _ = load_csv(args.dataset)
    replay_experiment(raw, json.loads(args.experiment.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
