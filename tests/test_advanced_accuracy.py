"""
Regression tests covering advanced leakage detection, multivariate anomalies,
Yeo-Johnson transforms, multivariate imputers (KNN / Iterative), modern
categorical/datetime encoders, fuzzy/tolerance deduplication, and cross-split overlap checks.
"""
import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.session import create_session, SESSIONS
from doctor.base import Decision, DetectionContext, Issue
from doctor.evaluate import Preprocessor
from doctor.experiment import MultiModelExperiment
from doctor.issues.duplicates.advise import DuplicateAdvisor
from doctor.issues.duplicates.detect import DuplicateDetector
from doctor.issues.duplicates.explain import explain_duplicates_issue, format_duplicates_badge
from doctor.issues.leakage.advise import LeakageAdvisor
from doctor.issues.leakage.detect import LeakageDetector
from doctor.issues.leakage.explain import explain_leakage_issue, format_leakage_badge
from doctor.issues.nulls.advise import NullAdvisor
from doctor.issues.nulls.fix import NullFixer
from doctor.issues.outliers.advise import OutlierAdvisor
from doctor.issues.outliers.detect import OutlierDetector
from doctor.issues.outliers.explain import explain_outliers_issue, format_outliers_badge
from doctor.issues.outliers.fix import OutlierFixer
from doctor.pipeline import RemediationPipeline
from doctor.split import check_cross_split_leakage


def test_leakage_nonlinear_categorical_group_and_descending_time():
    rng = np.random.default_rng(7)
    n = 240
    target = rng.choice([0, 1], p=[0.6, 0.4], size=n)

    # Symmetric +/- non-linear binary leak with near-zero linear Pearson correlation
    signs = rng.choice([-1.0, 1.0], size=n)
    nonlinear_leak = np.where(target == 1, signs * (12.0 + rng.normal(0, 0.2, n)), rng.normal(0, 0.25, n))

    # Categorical proxy deterministically mapping disposition codes to outcome
    cat_leak = np.where(
        target == 1,
        rng.choice(["payout_approved", "settled_claim"], size=n),
        rng.choice(["claim_denied", "withdrawn"], size=n),
    )

    # Repeated entity identifier across multiple rows
    patient_id = [f"PT_{i % 30:03d}" for i in range(n)]

    # High-cardinality non-repeated customer label (must NOT trigger categorical proxy)
    customer_name = [f"Cust_{i}" for i in range(n)]

    # Descending timestamps (newest first)
    event_date = pd.date_range("2025-01-01", periods=n, freq="h")[::-1]

    df = pd.DataFrame({
        "nonlinear_leak": nonlinear_leak,
        "disposition_code": cat_leak,
        "patient_id": patient_id,
        "customer_name": customer_name,
        "event_date": event_date.astype(str),
        "legit_noise": rng.normal(0, 1, size=n),
        "target": target,
    })

    issues = LeakageDetector().detect(df, ctx=DetectionContext(target_column="target", task_type="classification"))
    by_col = {i.column: i for i in issues}

    assert "nonlinear_leak" in by_col
    assert by_col["nonlinear_leak"].evidence["subtype"] == "nonlinear_proxy"
    assert by_col["nonlinear_leak"].severity == "high"
    assert by_col["nonlinear_leak"].certainty == "possible"
    assert by_col["nonlinear_leak"].evidence["nmi"] >= 0.70

    assert "disposition_code" in by_col
    assert by_col["disposition_code"].evidence["subtype"] == "categorical_proxy"
    assert by_col["disposition_code"].severity == "high"
    assert by_col["disposition_code"].certainty == "possible"

    assert "patient_id" in by_col
    assert by_col["patient_id"].evidence["subtype"] == "group_leak_risk"

    assert "event_date" in by_col
    assert by_col["event_date"].evidence["subtype"] == "time_order_risk"
    assert by_col["event_date"].evidence["direction"] == "descending"

    assert "customer_name" not in by_col
    assert "legit_noise" not in by_col

    advisor = LeakageAdvisor()
    rec_grp = advisor.advise(by_col["patient_id"], df, target="target")
    assert rec_grp.recommended == "group_split"
    assert "GROUP-SPLIT RISK" in format_leakage_badge(by_col["patient_id"])
    assert "NON-LINEAR PROXY" in format_leakage_badge(by_col["nonlinear_leak"])
    assert "CATEGORICAL PROXY" in format_leakage_badge(by_col["disposition_code"])
    assert "Non-Linear" in explain_leakage_issue(by_col["nonlinear_leak"])
    assert "Group Overlap" in explain_leakage_issue(by_col["patient_id"])

    # Pipeline reproduces group_split decision cleanly without mutating rows
    pipe = RemediationPipeline()
    pipe.record_decision(
        Decision(issue_id="leakage", column="patient_id", option_id="group_split", params={}, decided_by="user"),
        df,
    )
    code = pipe.export_reproduce_code()
    scope = {"pd": pd, "np": np}
    exec(code, scope)
    pd.testing.assert_frame_equal(scope["clean_dataset"](df, is_test=False), df)


def test_leakage_nonlinear_regression_and_epoch_timestamp():
    rng = np.random.default_rng(19)
    n = 200
    y = rng.uniform(1.0, 20.0, size=n)
    # Signed square-root leak gives near-zero linear correlation with positive y
    x_nl = rng.choice([-1.0, 1.0], size=n) * (y + rng.normal(0, 0.05, size=n))
    epoch_ts = np.arange(1_700_000_000, 1_700_000_000 + n * 60, 60)

    df = pd.DataFrame({
        "abs_proxy": x_nl,
        "event_time": epoch_ts,
        "target": y,
    })
    issues = LeakageDetector().detect(df, ctx=DetectionContext(target_column="target", task_type="regression"))
    by_col = {i.column: i for i in issues}
    assert by_col["abs_proxy"].evidence["subtype"] == "nonlinear_proxy"
    assert by_col["abs_proxy"].evidence["cv_score"] >= 0.90
    assert by_col["abs_proxy"].certainty == "possible"
    assert by_col["event_time"].evidence["subtype"] == "time_order_risk"


def test_multivariate_anomaly_detection_and_drop_isolation():
    rng = np.random.default_rng(42)
    n = 180
    x1 = rng.normal(40.0, 8.0, size=n)
    x2 = 2.5 * x1 + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame({"feat_a": x1, "feat_b": x2, "target": rng.choice([0, 1], size=n)})

    # Inject 2 off-manifold multivariate anomalies that look normal univariately
    df.loc[5, "feat_a"] = 52.0
    df.loc[5, "feat_b"] = 70.0
    df.loc[42, "feat_a"] = 25.0
    df.loc[42, "feat_b"] = 145.0

    issues = OutlierDetector().detect(df, ctx=DetectionContext(target_column="target"))
    mv = next((i for i in issues if i.evidence.get("subtype") == "multivariate_anomaly"), None)
    assert mv is not None
    assert mv.column == "__multivariate__"
    assert 5 in mv.evidence["row_indices"] and 42 in mv.evidence["row_indices"]
    assert "MULTIVARIATE" in format_outliers_badge(mv)
    assert "IsolationForest" in explain_outliers_issue(mv)

    rec = OutlierAdvisor().advise(mv, df, target="target", measure=False)
    assert rec.recommended == "leave"
    assert any(o.id == "drop_rows" for o in rec.options)

    train_df = df.iloc[:120].copy()
    test_df = df.iloc[120:].copy()
    pipe = RemediationPipeline()
    dec = Decision(
        issue_id="outliers",
        column="__multivariate__",
        option_id="drop_rows",
        params={"row_indices": mv.evidence["row_indices"]},
        decided_by="user",
    )
    pipe.record_decision(dec, train_df)
    tr_clean = pipe.transform(train_df, is_test=False)
    te_clean = pipe.transform(test_df, is_test=True)
    expected_dropped = sum(1 for ridx in mv.evidence["row_indices"] if ridx in train_df.index)
    assert len(tr_clean) == len(train_df) - expected_dropped
    assert 5 not in tr_clean.index and 42 not in tr_clean.index
    assert len(te_clean) == len(test_df)

    # Reproducibility check in minimal scope
    code = pipe.export_reproduce_code()
    scope = {"pd": pd, "np": np}
    exec(code, scope)
    pd.testing.assert_frame_equal(scope["clean_dataset"](train_df, is_test=False), tr_clean)


def test_power_transform_yeo_johnson_and_signed_skew_advisor():
    rng = np.random.default_rng(11)
    # Right-skewed series containing negative values and NaNs
    raw_pos = rng.lognormal(mean=2.0, sigma=1.2, size=80)
    vals = raw_pos - 10.0
    vals[3] = np.nan
    df_train = pd.DataFrame({"balance_delta": vals[:60], "target": rng.choice([0, 1], size=60)})
    df_test = pd.DataFrame({"balance_delta": vals[60:], "target": rng.choice([0, 1], size=20)})

    fixer = OutlierFixer()
    dec = Decision(issue_id="outliers", column="balance_delta", option_id="power_transform", params={}, decided_by="user")
    fitted = fixer.fit(df_train, dec)
    assert json.dumps(fitted)  # strictly JSON-serializable

    pipe = RemediationPipeline()
    pipe.record_decision(dec, df_train)
    tr_out = pipe.transform(df_train, is_test=False)
    te_out = pipe.transform(df_test, is_test=True)

    assert pd.isna(tr_out["balance_delta"].iloc[3])
    assert tr_out["balance_delta"].isna().sum() == 1
    assert abs(float(tr_out["balance_delta"].dropna().skew())) < 0.5

    code = pipe.export_reproduce_code()
    scope = {"pd": pd, "np": np}
    exec(code, scope)
    pd.testing.assert_frame_equal(scope["clean_dataset"](df_test, is_test=True), te_out)

    # Signed skewed issue puts power_transform in shortlist ahead of log_transform
    advisor = OutlierAdvisor()
    issue = Issue("outliers", "balance_delta", "medium", "possible", "Skewed fixture", "",
                  {"is_skewed": True})
    rec = advisor.advise(issue, df_train, target="target", measure=False)
    opt_ids = [option.id for option in rec.options]
    assert opt_ids.index("power_transform") < opt_ids.index("log_transform")


def test_outliers_route_handles_multivariate_sentinel():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        "x": np.concatenate([np.linspace(0, 10, 60), [5.0]]),
        "y": np.concatenate([np.linspace(0, 10, 60), [50.0]]),
        "target": [0, 1] * 30 + [1],
    })
    sess = create_session()
    sess.df = df
    sess.raw_df = df.copy()
    sess.target_column = "target"
    sess.task_type = "classification"
    try:
        client = TestClient(app)
        client.cookies.set("session_id", sess.session_id)
        resp = client.post(
            "/decide/outliers/apply",
            json={"column": "__multivariate__", "option_id": "drop_rows", "params": {"row_indices": [60]}},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["status"] == "success"
        assert payload["rows_dropped"] == 1
    finally:
        SESSIONS.pop(sess.session_id, None)


def test_null_knn_and_iterative_imputers_leak_free_and_reproducible():
    rng = np.random.default_rng(23)
    n = 120
    x1 = rng.normal(50.0, 10.0, size=n)
    x2 = 3.0 * x1 - 20.0 + rng.normal(0.0, 0.5, size=n)
    x1_true = x1.copy()
    x1[[4, 15, 29, 95, 105]] = np.nan
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": rng.choice([0, 1], size=n)})

    train_df = df.iloc[:80].copy()
    test_df = df.iloc[80:].copy()

    for strategy in ("knn", "iterative"):
        pipe = RemediationPipeline()
        dec = Decision(
            issue_id="nulls",
            column="x1",
            option_id=strategy,
            params={"target_column": "target"},
            decided_by="user",
        )
        step = pipe.record_decision(dec, train_df)
        assert json.dumps(step.fitted_params)
        assert "target" not in step.fitted_params.get("feature_cols", [])

        tr_clean = pipe.transform(train_df, is_test=False)
        te_clean = pipe.transform(test_df, is_test=True)
        assert tr_clean["x1"].isna().sum() == 0
        assert te_clean["x1"].isna().sum() == 0
        assert len(te_clean) == len(test_df)

        # Verify non-null test cells were untouched
        non_null_mask = test_df["x1"].notna()
        np.testing.assert_allclose(te_clean.loc[non_null_mask, "x1"], test_df.loc[non_null_mask, "x1"])

        # Verify imputed test values beat naive median baseline closely
        assert abs(float(te_clean.loc[95, "x1"]) - float(x1_true[95])) < 3.5

        # Verify standalone reproduce script produces exact same values
        code = pipe.export_reproduce_code()
        scope = {"pd": pd, "np": np}
        exec(code, scope)
        repro_te = scope["clean_dataset"](test_df, is_test=True)
        pd.testing.assert_frame_equal(repro_te, te_clean)

    # Shortlist check in NullAdvisor
    rec = NullAdvisor().advise(
        type("Iss", (), {"column": "x1", "evidence": {}, "module_id": "nulls"})(),
        train_df,
        target="target",
        measure=False,
    )
    opt_ids = [o.id for o in rec.options]
    assert "knn" in opt_ids and "iterative" in opt_ids


def test_preprocessor_modern_encodings_and_cyclical_dates():
    rng = np.random.default_rng(17)
    n_tr, n_te = 80, 30
    cats_high = [f"sku_{i % 25}" for i in range(n_tr)]
    cats_low = rng.choice(["north", "south"], size=n_tr)
    dates_tr = pd.date_range("2025-01-01", periods=n_tr, freq="D")
    y_tr = np.array([1 if int(s.split("_")[1]) % 2 == 0 else 0 for s in cats_high])

    X_tr = pd.DataFrame({"sku": cats_high, "region": cats_low, "created_at": dates_tr, "amt": rng.normal(10, 2, n_tr)})
    X_te = pd.DataFrame({
        "sku": [f"sku_{i % 25}" for i in range(n_te - 2)] + ["unseen_sku_999", None],
        "region": ["north"] * (n_te - 1) + ["west"],
        "created_at": pd.date_range("2025-06-01", periods=n_te, freq="D"),
        "amt": rng.normal(10, 2, n_te),
    })

    # Frequency encoding
    prep_freq = Preprocessor(categorical_encoding="frequency", cyclical_dates=True)
    X_tr_f = prep_freq.fit_transform(X_tr, y_tr)
    X_te_f = prep_freq.transform(X_te)
    assert "sku__freq" in X_tr_f.columns
    assert "created_at__month_sin" in X_tr_f.columns
    assert list(X_tr_f.columns) == list(X_te_f.columns)
    assert float(X_te_f["sku__freq"].iloc[-2]) == 0.0  # unseen SKU gets 0.0 frequency

    # Target encoding
    prep_te = Preprocessor(categorical_encoding="target")
    X_tr_t = prep_te.fit_transform(X_tr, y_tr)
    X_te_t = prep_te.transform(X_te)
    assert "sku__te" in X_tr_t.columns
    assert list(X_tr_t.columns) == list(X_te_t.columns)
    assert not X_te_t.isna().any().any()

    # Hybrid auto encoding (low-card onehot, high-card target)
    prep_auto = Preprocessor(max_categories=5, categorical_encoding="auto")
    X_tr_a = prep_auto.fit_transform(X_tr, y_tr)
    X_te_a = prep_auto.transform(X_te)
    assert "sku__te" in X_tr_a.columns
    assert any(c.startswith("region_") for c in X_tr_a.columns)
    assert list(X_tr_a.columns) == list(X_te_a.columns)

    # MultiModelExperiment integration
    y_te = rng.choice([0, 1], size=n_te)
    train_full = X_tr.copy(); train_full["target"] = y_tr
    test_full = X_te.copy(); test_full["target"] = y_te
    comp = MultiModelExperiment(random_seed=42, categorical_encoding="auto", cyclical_dates=True).run_experiment(
        train_full, test_full, target_column="target"
    )
    assert len(comp.results) >= 3


def test_fuzzy_numeric_tolerance_and_cross_split_duplicate_leakage():
    # Fuzzy text & scale-invariant float jitter beyond 4 decimals (std >> 1.0 so 0.005 < 0.015 * std)
    base_scores = np.linspace(10.0, 200.0, 20)
    df = pd.DataFrame({
        "full_name": ["Jonathan Smith" if i == 0 else (f"Johnathan Smith" if i == 1 else f"Person_{i}") for i in range(20)],
        "city": ["Austin" if i in (0, 1, 2, 3) else f"City_{i}" for i in range(20)],
        "score": [50.0 if i in (0, 1, 2) else (50.005 if i == 3 else base_scores[i]) for i in range(20)],
    })
    # Force row 2 & 3 to share exact same name to trigger numeric tolerance separately from fuzzy text
    df.loc[2, "full_name"] = "Claire Bennett"
    df.loc[3, "full_name"] = "Claire Bennett"

    issues = DuplicateDetector().detect(df)
    near = next((i for i in issues if i.evidence.get("kind") == "near"), None)
    assert near is not None
    assert near.evidence["near_duplicate_count"] >= 2
    assert "fuzzy text similarity" in near.evidence["variation_types"]
    assert "numeric tolerance" in near.evidence["variation_types"]

    # Digit-guarded non-collision check: Person_1 vs Person_10 sharing city/score must NOT match
    df_digits = pd.DataFrame({
        "name": ["Person_1", "Person_10"],
        "city": ["Austin", "Austin"],
        "score": [50.0, 50.0],
    })
    assert len(DuplicateDetector().detect(df_digits)) == 0

    # Cross-split overlap detection
    train_df = pd.DataFrame({"a": [1, 2, 3], "name": ["Alice", "Bob", "Cara"], "target": [0, 1, 0]})
    test_clean = pd.DataFrame({"a": [4, 5], "name": ["Dan", "Eve"], "target": [1, 0]})
    test_leaked = pd.DataFrame({"a": [2, 5], "name": ["  bob ", "Eve"], "target": [1, 0]})

    assert check_cross_split_leakage(train_df, test_clean, target_col="target") is None
    leak_issue = check_cross_split_leakage(train_df, test_leaked, target_col="target")
    assert leak_issue is not None
    assert leak_issue.severity == "high"
    assert leak_issue.evidence["overlap_count"] == 1
    assert "cross-split" in format_duplicates_badge(leak_issue.evidence).lower()
    assert "memorizing" in explain_duplicates_issue(leak_issue.evidence, kind="cross_split_leakage")
    assert DuplicateAdvisor().advise(leak_issue, train_df).recommended == "deduplicate_before_split"
