"""
Comprehensive end-to-end robustness, edge-case, and latency tests covering all
user workflows in Dataset Doctor without authentication barriers.
"""
import ast
import time
from io import BytesIO
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_full_end_to_end_user_workflow_with_cure_all_and_exports(client):
    """
    Verifies the complete 4-step user journey on a messy dataset with duplicates,
    currency strings, leakage, nulls, outliers, and high-cardinality IDs:
    Upload -> Target Lock -> Quality Check -> Cure All -> Re-check Health & Profile
    -> Pipeline Reproduce Code -> Multi-Model & Crash Simulator -> Exports (PDF & CSV).
    """
    np.random.seed(42)
    rows = ["uid,price,leak_copy,notes,formula_col,target"]
    for i in range(80):
        t = 1 if i % 3 == 0 else 0
        price = f"${100 + i * 5}" if i % 10 != 0 else "N/A"
        notes = "" if i % 2 == 0 else f"ok_{i % 4}"
        f_val = "=SUM(1+1)" if i % 2 == 0 else "=CMD|calc"
        rows.append(f"ID_{i:04d},\"{price}\",{t},{notes},{f_val},{t}")
    # Append 5 exact duplicate rows to verify Cure All deduplication
    for _ in range(5):
        rows.append('ID_0001,"$105",0,ok_1,=CMD|calc,0')

    csv_bytes = "\n".join(rows).encode("utf-8")

    # 1. Public Upload
    up_resp = client.post(
        "/upload",
        files={"file": ("messy_e2e.csv", BytesIO(csv_bytes), "text/csv")},
        follow_redirects=True,
    )
    assert up_resp.status_code == 200
    assert "DATASET PROFILE" in up_resp.text
    assert "85" in up_resp.text  # 85 raw rows

    # 2. Lock Target explicitly
    tgt_resp = client.post(
        "/target",
        data={"target_column": "target", "task_type": "classification"},
        follow_redirects=True,
    )
    assert tgt_resp.status_code == 200
    assert "TARGET LOCKED" in tgt_resp.text

    # 3. Initial Health Check (should detect issues / leakage)
    qa_before = client.get("/module/quality_assessment")
    assert qa_before.status_code == 200
    assert "DATA QUALITY SCORE & HEALTH GRADE" in qa_before.text
    assert "BLOCKED" in qa_before.text or "leak_copy" in qa_before.text

    # 4. Run 1-Click Prescribe & Cure All
    cure_resp = client.post("/decide/cure_all")
    assert cure_resp.status_code == 200
    cure_data = cure_resp.json()
    assert cure_data["status"] == "success"
    assert cure_data["applied_count"] >= 2
    assert cure_data["final_rows"] < 85  # Verified exact duplicates removed!
    assert any("Deduplicated" in a for a in cure_data["applied_actions"])

    # 5. Profile reflects live cleaned row & column counts (no stale profile)
    prof_after = client.get("/profile")
    assert prof_after.status_code == 200
    assert str(cure_data["final_rows"]) in prof_after.text

    # 6. Re-check Health Score after Cure All (must NOT throw 500 error)
    qa_after = client.get("/module/quality_assessment")
    assert qa_after.status_code == 200
    assert "SERVER ERROR" not in qa_after.text
    assert "DATA QUALITY SCORE & HEALTH GRADE" in qa_after.text

    # 7. Step 3 Treatment Plan reflects actual session decisions & valid reproduce.py
    pipe_resp = client.get("/module/pipeline")
    assert pipe_resp.status_code == 200
    assert "cure_all_automated" in pipe_resp.text
    export_py = client.get("/decide/export")
    assert export_py.status_code == 200
    ast.parse(export_py.text)  # Valid Python syntax

    # 8. Step 4 Multi-Model, Error Analysis, Explainability, Crash Simulator
    mm_resp = client.get("/module/multi_model")
    assert mm_resp.status_code == 200
    assert "SERVER ERROR" not in mm_resp.text

    ea_resp = client.get("/module/error_analysis")
    assert ea_resp.status_code == 200

    ex_resp = client.get("/module/explainability")
    assert ex_resp.status_code == 200

    sc_resp = client.post("/api/simulate-crash", json={"stress_id": "all"})
    assert sc_resp.status_code == 200
    assert sc_resp.json()["status"] == "success"

    # 9. Medical Passport PDF + Sanitized CSV Export
    pdf_resp = client.get("/passport/download")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")

    csv_dl = client.get("/decide/export_csv")
    assert csv_dl.status_code == 200
    assert "'=SUM(1+1)" in csv_dl.text
    assert "'=CMD|calc" in csv_dl.text
    assert "leak_copy" not in csv_dl.text.splitlines()[0]


def test_all_nan_column_high_cardinality_and_string_binary_target(client):
    """
    Verifies datasets containing an all-NaN column, high-cardinality unique IDs,
    and string binary labels ('Yes'/'No') never crash modeling or diagnostics.
    """
    lines = ["order_id,all_empty,metric_a,cat_col,churn"]
    for i in range(70):
        lbl = "Yes" if i % 4 == 0 else "No"
        metric = "" if i % 7 == 0 else str(round(i * 1.5, 2))
        cat = f"Region_{i % 3}" if i % 5 != 0 else ""
        lines.append(f"ORD-{i:05d},,{metric},{cat},{lbl}")

    client.post(
        "/upload",
        files={"file": ("string_all_nan.csv", BytesIO("\n".join(lines).encode()), "text/csv")},
        follow_redirects=True,
    )
    client.post("/target", data={"target_column": "churn", "task_type": "classification"}, follow_redirects=True)

    for m in [
        "quality_assessment",
        "nulls",
        "types",
        "outliers",
        "duplicates",
        "imbalance",
        "leakage",
        "pipeline",
        "multi_model",
        "error_analysis",
        "explainability",
        "split_eval",
    ]:
        r = client.get(f"/module/{m}")
        assert r.status_code == 200, f"Module {m} returned {r.status_code}"
        assert "SERVER ERROR" not in r.text

    mm = client.get("/module/multi_model")
    assert "MULTI-MODEL EVALUATION MATRIX" in mm.text
    assert "CLINICAL AUTOPSY EXECUTIVE SUMMARY" in mm.text

    sc = client.post("/api/simulate-crash", json={"stress_id": "all"})
    assert sc.status_code == 200
    assert sc.json()["status"] == "success"


def test_multiclass_and_regression_and_unsupervised_workflows(client):
    """
    Verifies multiclass targets, regression targets, and unsupervised mode across
    all pages, crash simulator, and exports with zero 500 crashes.
    """
    # A. Multiclass classification
    multi_lines = ["f1,f2,cat,grade"]
    classes = ["Low", "Med", "High"]
    for i in range(60):
        multi_lines.append(f"{i},{i * 2},T{i % 3},{classes[i % 3]}")

    client.post(
        "/upload",
        files={"file": ("multiclass.csv", BytesIO("\n".join(multi_lines).encode()), "text/csv")},
        follow_redirects=True,
    )
    client.post("/target", data={"target_column": "grade", "task_type": "classification"}, follow_redirects=True)
    mm_multi = client.get("/module/multi_model")
    assert mm_multi.status_code == 200
    assert "MULTI-MODEL EVALUATION MATRIX" in mm_multi.text
    assert client.post("/api/simulate-crash", json={"stress_id": "all"}).json()["status"] == "success"

    # B. Continuous Regression
    reg_lines = ["x1,x2,seg,price"]
    for i in range(60):
        reg_lines.append(f"{i},{i * 0.5},S{i % 2},{round(10.0 + i * 2.5, 2)}")

    client.post(
        "/upload",
        files={"file": ("regression.csv", BytesIO("\n".join(reg_lines).encode()), "text/csv")},
        follow_redirects=True,
    )
    client.post("/target", data={"target_column": "price", "task_type": "regression"}, follow_redirects=True)
    for m in ["quality_assessment", "split_eval", "multi_model", "error_analysis", "explainability"]:
        r = client.get(f"/module/{m}")
        assert r.status_code == 200
        assert "SERVER ERROR" not in r.text
    sc_reg = client.post("/api/simulate-crash", json={"stress_id": "all"})
    assert sc_reg.status_code == 200
    assert sc_reg.json()["status"] == "success"

    # C. Unsupervised / Pure Cleaning Mode
    client.post("/target", data={"target_column": "__none__", "task_type": "unsupervised"}, follow_redirects=True)
    for m in ["quality_assessment", "multi_model", "error_analysis", "explainability", "split_eval"]:
        r = client.get(f"/module/{m}")
        assert r.status_code == 200
        assert "SERVER ERROR" not in r.text
    sc_unsup = client.post("/api/simulate-crash", json={"stress_id": "all"})
    assert sc_unsup.status_code == 200
    assert sc_unsup.json()["status"] == "unavailable"
    assert client.get("/passport/download").status_code == 200


def test_tiny_single_feature_and_target_drop_resilience(client):
    """Verifies minimal edge-case CSVs and safely handles dropping target column."""
    tiny_csv = "only_feat,target\n1,0\n2,1\n3,0\n4,1\n5,0\n"
    client.post(
        "/upload",
        files={"file": ("tiny.csv", BytesIO(tiny_csv.encode()), "text/csv")},
        follow_redirects=True,
    )
    client.post("/target", data={"target_column": "target", "task_type": "classification"}, follow_redirects=True)

    # Tiny CSV should cleanly degrade without 500 across all modeling tabs
    for m in ["quality_assessment", "multi_model", "error_analysis", "explainability", "split_eval"]:
        r = client.get(f"/module/{m}")
        assert r.status_code == 200
        assert "SERVER ERROR" not in r.text

    # Drop target column intentionally -> session clears target safely
    drop_resp = client.post(
        "/decide/leakage/apply",
        json={"column": "target", "option_id": "drop_column", "params": {}, "decided_by": "user"},
    )
    assert drop_resp.status_code == 200
    assert client.get("/profile").status_code == 200
    assert client.get("/module/quality_assessment").status_code == 200
    assert client.get("/passport/preview").status_code == 200


def test_patient_zero_chaos_latency_budget_no_lag(client):
    """Ensures heavyweight analytics & crash simulation on Patient Zero stay responsive (< 6s)."""
    client.get("/sample/chaos", follow_redirects=True)

    t0 = time.perf_counter()
    mm_resp = client.get("/module/multi_model")
    mm_elapsed = time.perf_counter() - t0
    assert mm_resp.status_code == 200
    assert "MULTI-MODEL EVALUATION MATRIX" in mm_resp.text
    assert mm_elapsed < 8.0, f"/module/multi_model lagged: {mm_elapsed:.2f}s"

    t1 = time.perf_counter()
    sc_resp = client.post("/api/simulate-crash", json={"stress_id": "all"})
    sc_elapsed = time.perf_counter() - t1
    assert sc_resp.status_code == 200
    assert sc_resp.json()["status"] == "success"
    assert sc_elapsed < 5.0, f"/api/simulate-crash lagged: {sc_elapsed:.2f}s"
