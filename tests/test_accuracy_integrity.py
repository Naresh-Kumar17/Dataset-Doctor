"""
Regression tests verifying accuracy, split-first isolation, preprocessor consistency,
multiclass/regression support, and detector/pipeline/MCP integrity.
"""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from doctor.api import DatasetDoctor
from doctor.base import Decision, DetectionContext
from doctor.diagnostics import ModelErrorAnalyzer
from doctor.evaluate import Preprocessor, evaluate_split
from doctor.experiment import MultiModelExperiment
from doctor.issues.duplicates.detect import DuplicateDetector
from doctor.issues.duplicates.fix import DuplicateFixer
from doctor.issues.imbalance.advise import ImbalanceAdvisor
from doctor.issues.imbalance.detect import ImbalanceDetector
from doctor.issues.nulls.detect import NullDetector
from doctor.issues.outliers.advise import OutlierAdvisor
from doctor.issues.outliers.detect import OutlierDetector
from doctor.issues.outliers.fix import OutlierFixer
from doctor.issues.types.detect import TypeDetector
from doctor.issues.types.fix import TypeFixer
from doctor.mcp import DatasetDoctorMCPServer
from doctor.pipeline import RemediationPipeline
from doctor.quality import DataQualityAssessor
from doctor.split import SplitConfig, split_dataset


def test_preprocessor_unseen_category_and_datetime_expansion():
    train = pd.DataFrame({
        "cat": ["A", "B", "C", "A", "B"],
        "joined": pd.to_datetime(["2023-01-10", "2023-02-15", "2023-03-20", "2023-04-05", "2023-05-01"]),
        "num": [1.0, 2.0, np.inf, 4.0, 5.0],
    })
    test = pd.DataFrame({
        "cat": ["A", "B", "Z_UNSEEN"],
        "joined": pd.to_datetime(["2024-06-01", "2024-07-02", "2024-08-03"]),
        "num": [10.0, np.nan, 30.0],
    })

    prep = Preprocessor(max_categories=25, impute_strategy="median", reserve_unknown=True)
    X_tr = prep.fit_transform(train)
    X_te = prep.transform(test)

    assert "joined__year" in X_tr.columns
    assert "joined__dayofweek" in X_tr.columns
    assert not any(c.startswith("joined_2023") for c in X_tr.columns)
    assert X_te.isna().sum().sum() == 0

    # Unseen 'Z_UNSEEN' must NOT collide with known reference class 'A'
    row_a = X_te.iloc[0][["cat_A", "cat_B", "cat_C"]].tolist()
    row_unseen = X_te.iloc[2][["cat_A", "cat_B", "cat_C"]].tolist()
    assert row_a == [1.0, 0.0, 0.0]
    assert row_unseen == [0.0, 0.0, 0.0]


def test_evaluate_split_multiclass_and_stratify_flag():
    rng = np.random.default_rng(42)
    n = 180
    df = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.uniform(size=n),
        "target": np.tile(["alpha", "beta", "gamma"], n // 3),
    })

    split = split_dataset(df, target="target", task_type="classification", config=SplitConfig(test_size=0.2, random_state=42, stratify=False))
    assert len(split.train_df) == 144 and len(split.test_df) == 36

    res = evaluate_split(split.train_df, split.test_df, target="target", task_type="classification", fast=True, random_seed=42)
    assert "f1" in res.train_cv_mean
    assert "pr_auc" in res.test_scores
    assert 0.0 <= res.test_scores["accuracy"] <= 1.0


def test_multi_model_minority_zero_and_regression_and_error_analyzer():
    rng = np.random.default_rng(42)
    n = 200
    # Minority class is 0 (10%), majority class is 1 (90%)
    y = np.array([0] * 20 + [1] * 180)
    x1 = np.where(y == 0, rng.normal(-3.0, 0.5, size=n), rng.normal(2.0, 0.5, size=n))
    df_bin = pd.DataFrame({"x1": x1, "x2": rng.normal(size=n), "target": y})
    split = split_dataset(df_bin, target="target", task_type="classification", random_seed=42)

    exp = MultiModelExperiment(random_seed=42)
    comp = exp.run_experiment(split.train_df, split.test_df, target_column="target")
    assert comp.task_type == "classification"
    assert comp.preprocessor is not None
    # Verify test_recall measures minority class 0 (not 0.0 or blindly majority 1.0)
    rf_res = next(r for r in comp.results if r.model_name == "Random Forest")
    assert rf_res.test_recall > 0.7

    # Error analyzer reuses fitted preprocessor without crashing on multiclass or fitted models
    prof = ModelErrorAnalyzer(top_n_errors=3).analyze(
        rf_res.fitted_model,
        split.test_df,
        target_column="target",
        feature_columns=comp.feature_columns,
        preprocessor=comp.preprocessor,
    )
    assert prof.total_samples == len(split.test_df)

    # Regression multi-model matrix
    x_reg = rng.uniform(0, 20, size=n)
    df_reg = pd.DataFrame({"x": x_reg, "noise": rng.normal(size=n), "y": 4.0 * x_reg + 5.0 + rng.normal(0, 1.0, size=n)})
    split_reg = split_dataset(df_reg, target="y", task_type="regression", random_seed=42)
    reg_comp = exp.run_experiment(split_reg.train_df, split_reg.test_df, target_column="y", task_type="regression")
    assert reg_comp.task_type == "regression"
    assert len(reg_comp.results) == 4
    assert any((r.test_r2 or 0.0) > 0.85 for r in reg_comp.results)

    # Multiclass error analysis support
    df_mc = pd.DataFrame({
        "f1": rng.normal(size=120),
        "seg": rng.choice(["S1", "S2"], size=120),
        "target": rng.choice([0, 1, 2], size=120),
    })
    sp_mc = split_dataset(df_mc, target="target", random_seed=42)
    comp_mc = exp.run_experiment(sp_mc.train_df, sp_mc.test_df, target_column="target")
    rf_mc = next(r for r in comp_mc.results if r.model_name == "Random Forest")
    mc_prof = ModelErrorAnalyzer().analyze(
        rf_mc.fitted_model,
        sp_mc.test_df,
        target_column="target",
        feature_columns=comp_mc.feature_columns,
        preprocessor=comp_mc.preprocessor,
    )
    assert mc_prof.total_samples == len(sp_mc.test_df)


def test_detector_and_fixer_edge_case_guards():
    # 1. NullDetector must NOT miscount real np.nan / None as hidden strings 'nan'/'none'
    df_null = pd.DataFrame({"note": pd.Series([None, np.nan, "ok", "valid", "clean"], dtype=object)})
    null_issues = NullDetector().detect(df_null)
    assert len(null_issues) == 1
    assert null_issues[0].evidence["nan_count"] == 2
    assert null_issues[0].evidence["hidden_token_counts"] == {}

    # 2. DuplicateDetector catches conflicting labels with NaN features and ignores 'valid'/'paid' IDs
    df_dup = pd.DataFrame({
        "f1": [10, 10, 20, 30],
        "f_nan": [np.nan, np.nan, 1.0, 2.0],
        "paid": [100, 100, 200, 300],
        "target": [0, 1, 0, 1],
    })
    dup_issues = DuplicateDetector().detect(df_dup, ctx=DetectionContext(target_column="target"))
    kinds = {i.evidence.get("kind") for i in dup_issues}
    assert "conflicting" in kinds
    assert not any(i.column == "paid" and i.evidence.get("kind") == "id" for i in dup_issues)

    # DuplicateFixer normalize_and_drop normalizes test strings while preserving test row count
    fixer_dup = DuplicateFixer()
    dec_norm = Decision(issue_id="duplicates", column=None, option_id="normalize_and_drop", params={}, decided_by="user")
    fitted_dup = fixer_dup.fit(df_dup, dec_norm)
    test_norm = fixer_dup.transform(pd.DataFrame({"txt": [" Alice ", "ALICE"]}), fitted_dup, is_test=True)
    assert len(test_norm) == 2
    assert test_norm["txt"].tolist() == ["alice", "alice"]

    # 3. OutlierDetector ignores valid heart_rate > 100 and OutlierAdvisor handles regression & NaN preservation
    rng = np.random.default_rng(7)
    hr = rng.normal(75.0, 8.0, size=100)
    hr[10] = 148.0  # Normal tachycardia / exercise heart rate, NOT a percentage > 100
    df_hr = pd.DataFrame({"heart_rate": hr, "x": rng.normal(size=100), "y": rng.normal(100, 10, size=100)})
    hr_issues = OutlierDetector().detect(df_hr)
    assert not any(i.column == "heart_rate" and i.evidence.get("subtype") == "impossible_values" for i in hr_issues)

    # OutlierAdvisor regression measurement + drop_rows preserving NaNs
    df_reg_out = pd.DataFrame({
        "val": list(rng.normal(50, 5, size=60)) + [500.0, np.nan],
        "other": rng.normal(size=62),
        "y": rng.normal(10, 2, size=62),
    })
    out_issues = OutlierDetector().detect(df_reg_out, ctx=DetectionContext(target_column="y", task_type="regression"))
    if out_issues:
        rec = OutlierAdvisor().advise(out_issues[0], df_reg_out, target="y", measure=True)
        assert rec.recommended in ("leave", "clip_percentile", "clip_iqr", "drop_rows", "log_transform", "set_to_null")
    out_fixer = OutlierFixer()
    dec_drop = Decision(issue_id="outliers", column="val", option_id="drop_rows", params={}, decided_by="user")
    f_out = out_fixer.fit(df_reg_out, dec_drop)
    dropped_df = out_fixer.transform(df_reg_out, dec_drop, f_out, is_test=False)
    assert dropped_df["val"].isna().sum() == 1

    # 4. Balanced 6-class dataset should NOT trigger false positive imbalance warning
    df_6cls = pd.DataFrame({
        "f1": rng.normal(size=120),
        "target": np.tile(["c0", "c1", "c2", "c3", "c4", "c5"], 20),
    })
    assert ImbalanceDetector().detect(df_6cls, ctx=DetectionContext(target_column="target")) == []

    # 5. TypeDetector samples past row 100 and TypeFixer preserves NaNs in boolean encoding
    late_dates = ["2022-01-01"] * 120 + ["2023-05-09"] * 80
    df_types = pd.DataFrame({
        "acct": ["($1,200.50)", "$50.00", "($10.00)"] + ["$20.00"] * 197,
        "flag": ["yes", "no", np.nan] + ["yes"] * 197,
        "dt": late_dates,
    })
    t_issues = TypeDetector().detect(df_types)
    t_by_col = {i.column: i for i in t_issues}
    assert t_by_col["acct"].evidence["kind"] == "text_number"
    assert t_by_col["dt"].evidence["kind"] == "date"

    tf = TypeFixer()
    f_bool = tf.fit(df_types, Decision(issue_id="types", column="flag", option_id="encode_boolean", params={}, decided_by="user"))
    out_bool = tf.transform(df_types, f_bool)
    assert pd.isna(out_bool.loc[2, "flag"])


def test_pipeline_quality_and_sdk_mcp_split_integrity(tmp_path):
    # 1. Pipeline outlier drop_rows exports cleanly with keep_default_na=False
    pipe = RemediationPipeline()
    df_p = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 500.0], "target": [0, 1, 0, 1, 0]})
    pipe.record_decision(Decision(issue_id="outliers", column="x", option_id="drop_rows", params={}, decided_by="user"), train_df=df_p)
    code = pipe.export_reproduce_code("raw.csv")
    assert "keep_default_na=False" in code
    assert "data['x'].isna()" in code

    # 2. Quality assessment does NOT auto-resolve near duplicates when only keep_first is recorded
    df_q = pd.DataFrame({
        "name": ["Alice", "Alice", "alice "],
        "target": [0, 0, 0],
    })
    qa = DataQualityAssessor().assess(
        df_q,
        target_column="target",
        decisions=[Decision(issue_id="duplicates", column=None, option_id="keep_first", params={}, decided_by="user")],
    )
    dup_sum = qa.domain_summaries["duplicates"]
    assert dup_sum.resolved_issues == 1
    assert dup_sum.unresolved_issues == 1

    # 3. SDK split-first auto_remediate + evaluate + ai_consult
    df_sdk = pd.DataFrame({
        "a": [1.0, 2.0, np.nan, 4.0, 5.0] * 10,
        "leak": [0, 1, 0, 1, 0] * 10,
        "target": [0, 1, 0, 1, 0] * 10,
    })
    doc = DatasetDoctor.from_dataframe(df_sdk, target="target")
    doc.auto_remediate()
    assert doc.train_df is not None and doc.test_df is not None
    ev = doc.evaluate(fast_mode=True)
    assert "f1" in ev.test_scores
    rep = doc.ai_consult(provider="offline")
    assert rep.patient_status in ("STABLE", "EXCELLENT", "GUARDED", "CRITICAL")

    # 4. MCP audit reflects applied remediation & evaluates cleaned dataset
    csv_path = tmp_path / "mcp_test.csv"
    df_sdk.to_csv(csv_path, index=False)
    srv = DatasetDoctorMCPServer()
    srv.call_tool("doctor_load_dataset", {"file_path": str(csv_path), "target_column": "target"})
    before_audit = srv.call_tool("doctor_audit_quality", {})
    srv.call_tool("doctor_apply_remediation", {"issue_id": "leakage", "method": "drop_column", "column": "leak"})
    after_audit = srv.call_tool("doctor_audit_quality", {})
    assert after_audit["quality_score"] > before_audit["quality_score"]
    eval_out = srv.call_tool("doctor_evaluate_baseline", {"fast_mode": True})
    assert "accuracy" in eval_out["test_scores"]


def test_decide_does_not_overwrite_uploaded_session_with_sample():
    client = TestClient(app)
    csv_bytes = b"col_a,col_b,target\n1,10,0\n2,20,1\n3,30,0\n4,40,1\n5,50,0\n6,60,1\n"
    up = client.post("/upload", files={"file": ("custom.csv", csv_bytes, "text/csv")}, headers={"x-requested-with": "XMLHttpRequest"})
    assert up.status_code == 200
    if "session_id" in up.cookies:
        client.cookies.set("session_id", up.cookies["session_id"])

    # Column 'notes' exists in SAMPLE_NULLS, NOT custom.csv -> must return 404, NOT switch session!
    bad = client.post("/decide/apply", json={"column": "notes", "option_id": "median"})
    assert bad.status_code == 404
    prof = client.get("/profile")
    assert prof.status_code == 200
    assert "custom.csv" in prof.text


def test_export_csv_roundtrip_preserves_nulls_honest_scores_and_target():
    client = TestClient(app)
    rng = np.random.default_rng(123)
    n = 60
    df = pd.DataFrame({
        "patient_id": [f"PT_{i:03d}" for i in range(n)],
        "city": ["Austin" if i % 5 != 0 else np.nan for i in range(n)],
        "score_txt": [f"${50 + i}" if i % 4 != 0 else np.nan for i in range(n)],
        "flag_mix": rng.choice(["Yes", "No", "True", "False", "1", "0"], size=n),
        "leak_copy": [0 if i % 3 else 1 for i in range(n)],
        "outcome_main": [0 if i % 3 else 1 for i in range(n)],
    })
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    up1 = client.post("/upload", files={"file": ("raw.csv", csv_bytes, "text/csv")}, headers={"x-requested-with": "XMLHttpRequest"})
    assert up1.status_code == 200
    sid1 = up1.cookies.get("session_id")

    # Clean everything via Cure All
    cure = client.post("/decide/cure_all")
    assert cure.status_code == 200

    # Export CSV and verify no literal 'nan' strings corrupt object columns
    dl = client.get("/decide/export_csv")
    assert dl.status_code == 200
    assert ",nan," not in dl.text and ",nan\n" not in dl.text

    # Re-upload exported CSV into a fresh session and confirm consistent score & target
    client2 = TestClient(app)
    up2 = client2.post(
        "/upload",
        files={"file": ("cleaned_dataset.csv", dl.content, "text/csv")},
        headers={"x-requested-with": "XMLHttpRequest"},
    )
    assert up2.status_code == 200
    sid2 = up2.cookies.get("session_id")

    from app.session import get_session
    sess1 = get_session(sid1)
    sess2 = get_session(sid2)
    assert sess2.target_column == "outcome_main"

    qa1 = DataQualityAssessor().assess(
        sess1.df, target_column=sess1.target_column, task_type=sess1.task_type,
        decisions=sess1.decisions, already_applied=True,
    )
    qa2 = DataQualityAssessor().assess(
        sess2.df, target_column=sess2.target_column, task_type=sess2.task_type,
        decisions=[], already_applied=True,
    )
    assert qa2.overall_score == qa1.data_score
    assert qa1.overall_score == 100 and qa2.overall_score == 100

    # Stale prior null decision must NOT mask new nulls introduced later (already_applied=True)
    df_stale = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0], "target": [0, 1, 0, 1, 0, 1]})
    qa_stale = DataQualityAssessor().assess(
        df_stale,
        target_column="target",
        decisions=[Decision(issue_id="nulls", column="x", option_id="median", params={}, decided_by="user")],
        already_applied=True,
    )
    assert qa_stale.overall_score < 100
    assert qa_stale.domain_summaries["nulls"].unresolved_issues == 1
