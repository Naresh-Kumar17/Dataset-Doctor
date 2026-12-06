"""
Unit tests for Dataset Doctor Terminal CLI (Phase 18).
"""
import json
from pathlib import Path
import pytest

from doctor.cli import main


@pytest.fixture
def clean_csv():
    root = Path(__file__).resolve().parent.parent
    return str(root / "data" / "planted" / "clean_control.csv")


@pytest.fixture
def leak_csv():
    root = Path(__file__).resolve().parent.parent
    return str(root / "data" / "planted" / "leakage.csv")


def test_cli_version(capsys):
    ret = main(["version"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "Dataset Doctor CLI version" in captured.out


def test_cli_profile_stdout(clean_csv, capsys):
    ret = main(["profile", clean_csv, "--target", "target"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "DATASET DOCTOR: PROFILE" in captured.out
    assert "500 rows x 6 columns" in captured.out


def test_cli_profile_json(clean_csv, capsys):
    ret = main(["profile", clean_csv, "--target", "target", "--json"])
    assert ret == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["n_rows"] == 500
    assert data["n_cols"] == 6
    assert data["target_column"] == "target"


def test_cli_audit_report(clean_csv, tmp_path):
    report_file = tmp_path / "report.json"
    ret = main(["audit", clean_csv, "--target", "target", "--out", str(report_file)])
    assert ret == 0
    assert report_file.exists()

    with open(report_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["quality_score"] == 100
    assert data["can_train"] is True


def test_cli_audit_strict_mode(leak_csv, clean_csv):
    # Leakage file in strict mode must exit with code 1
    ret_leak = main(["audit", leak_csv, "--target", "target", "--strict"])
    assert ret_leak == 1

    # Clean file in strict mode must exit with code 0
    ret_clean = main(["audit", clean_csv, "--target", "target", "--strict"])
    assert ret_clean == 0


def test_cli_check_leaks_strict(leak_csv, clean_csv):
    # Strict mode should exit 1 when leaks detected
    ret_leak = main(["check-leaks", leak_csv, "--target", "target", "--strict"])
    assert ret_leak == 1

    # Clean file should exit 0
    ret_clean = main(["check-leaks", clean_csv, "--target", "target", "--strict"])
    assert ret_clean == 0


def test_cli_evaluate(clean_csv, capsys):
    ret = main(["evaluate", clean_csv, "--target", "target", "--fast"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "MODEL EVALUATION" in captured.out
    assert "TRAIN CROSS-VALIDATION SCORES" in captured.out
    assert "HONEST TEST SET PERFORMANCE" in captured.out


def test_cli_audit_with_windows_legacy_output_encoding(clean_csv):
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "doctor.cli", "audit", clean_csv, "--target", "target"],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        capture_output=True, encoding="cp1252", check=True,
    )
    assert "TRAINING_READY" in result.stdout


@pytest.mark.parametrize(("flag", "column", "expected"), [
    ("--group-column", "entity", "Grouped by 'entity'"),
    ("--time-column", "observed", "Chronological by 'observed'"),
])
def test_cli_structured_evaluation(tmp_path, capsys, flag, column, expected):
    path = tmp_path / "structured.csv"
    rows = ["entity,observed,feature,target"]
    rows.extend(
        f"{group},2026-01-{group + 1:02d},{label * 10 + sample},{label}"
        for group in reversed(range(10))
        for sample in range(3)
        for label in range(2)
    )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    args = ["evaluate", str(path), "--target", "target", "--fast"]
    assert main([*args, flag, column]) == 0
    result = capsys.readouterr()
    assert expected in result.out
    assert "48 train, 12 test" in result.out
    assert "F1              : 1.0000" in result.out
    assert main([*args, flag, "target"]) == 1
    assert "non-target split column" in capsys.readouterr().err


def test_cli_consult(clean_csv, capsys, tmp_path):
    out_file = tmp_path / "discharge_summary.md"
    ret = main(["consult", clean_csv, "--target", "target", "--out", str(out_file)])
    assert ret == 0
    assert out_file.exists()
    captured = capsys.readouterr()
    assert "CLINICAL CONSULTATION & DISCHARGE SUMMARY" in captured.out

    # JSON output test
    ret_json = main(["consult", clean_csv, "--target", "target", "--json"])
    assert ret_json == 0
    captured_json = capsys.readouterr()
    data = json.loads(captured_json.out)
    assert "patient_status" in data
    assert "prescriptions" in data

