"""Run a small set of audit mutations without editing the source tree."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

MUTATIONS = {
    "stress_uses_heldout_labels": (
        "doctor.simulator",
        "le.fit(y_tr_series).transform(y_tr_series)",
        "le.fit(pd.concat([y_tr_series, y_te_series])).transform(y_tr_series)",
        "test_CV04_stress_label_encoder_only_fits_training",
    ),
    "attribution_does_not_refit_remediation": (
        "doctor.api",
        "remediation_decisions=self.pipeline.decisions if self.pipeline else None,",
        "remediation_decisions=None,",
        "test_CV05_sdk_attribution_remediation_is_fitted_after_validation_split",
    ),
    "identifier_excluded_before_clone_check": (
        "doctor.issues.leakage.detect",
        "if col == target_col:",
        'if col == target_col or col.lower() == "id":',
        "test_LEAK03_identifier_named_id_is_checked_for_exact_clone",
    ),
    "ignore_csv_width": (
        "doctor.loader",
        "if record and len(record) != len(header):",
        "if False:",
        "test_ING04_ragged_row_is_rejected",
    ),
    "research_fit_uses_validation_rows": (
        "doctor.research_evaluation",
        "model.fit(x_fit, fit[config.target])",
        "model.fit(x_val, validate[config.target])",
        "tests/test_research.py::test_real_fit_and_diagnosis_row_access_and_poisoned_outer",
    ),
    "research_allows_duplicate_outer_records": (
        "doctor.research_evaluation",
        "if set(duplicate_keys.loc[split.train_indices]) & set(duplicate_keys.loc[split.test_indices]):",
        "if False:",
        "tests/test_research.py::test_duplicate_observations_crossing_holdout_are_rejected",
    ),
    "research_disables_cached_final_result": (
        "doctor.research",
        'return record["result"]',
        'raise ResearchError("Another final score was requested.")',
        "tests/test_research.py::test_persistent_lifecycle_concurrent_export_and_replay",
    ),
}


def _node(test):
    return test if "::" in test else f"tests/test_post_audit.py::{test}"


def run_mutant(name):
    import pytest

    module_name, original, mutated, test = MUTATIONS[name]
    module = importlib.import_module(module_name)
    path = Path(module.__file__)
    source = path.read_text(encoding="utf-8-sig")
    if source.count(original) != 1:
        raise ValueError(f"{name} must change exactly one source location.")
    exec(compile(source.replace(original, mutated), str(path), "exec"), vars(module))
    return pytest.main(["-q", "--tb=no", "-p", "no:cacheprovider", _node(test)])


def main():
    if len(sys.argv) == 2:
        return run_mutant(sys.argv[1])
    results = {}
    for name, (_, _, _, test) in MUTATIONS.items():
        run = subprocess.run([sys.executable, "-m", "tools.audit_mutations", name],
                             capture_output=True, text=True, timeout=60)
        failed_assertion = run.returncode == 1 and f"FAILED {_node(test)}" in run.stdout.replace(chr(92), "/")
        results[name] = {"killed": failed_assertion, "exit_code": run.returncode,
                         "stdout": run.stdout, "stderr": run.stderr}
    print(json.dumps(results, indent=2))
    return int(not all(item["killed"] for item in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
