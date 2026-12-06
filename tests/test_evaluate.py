"""
Unit tests for doctor/evaluate.py and doctor/compare.py (Phase 3: Evaluation Engine).
Verifies:
1. Fixed Random Forest evaluates 5-fold CV on train and single score on untouched test.
2. Imbalance safety guard: Minority class < 20% flags accuracy as unreliable.
3. Majority baseline: Always-predict-majority model shows ~85% accuracy and 0.0 minority recall on accident data.
4. Noise estimation: is_significant() classifies score differences within CV std as 'within noise'.
5. Small dataset guard: Datasets < 500 rows produce noisy comparison warning.
6. Split-order demo: Oversampling before split inflates test recall vs split-first (synthetic leakage proof).
7. Regression evaluation: Computes R2, RMSE, and MAE.
"""
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

from doctor.split import split_dataset
from doctor.evaluate import evaluate_split, is_significant, EvalResult
from doctor.compare import compare_evaluations, run_split_order_demo


ACCIDENT_CSV = Path(__file__).resolve().parent.parent / "data" / "samples" / "accident.csv"


@pytest.fixture
def accident_df():
    """Loads the real road accident dataset (2000 rows, 85/15 ratio)."""
    assert ACCIDENT_CSV.exists(), f"Accident dataset not found at {ACCIDENT_CSV}"
    return pd.read_csv(ACCIDENT_CSV)


def test_evaluate_split_classification_fast_mode(accident_df):
    """Gate 3: 5-fold CV on train and final score on test using fast mode."""
    split = split_dataset(accident_df, target="severe_accident", random_seed=42)
    res = evaluate_split(
        train_df=split.train_df,
        test_df=split.test_df,
        target="severe_accident",
        task_type="classification",
        fast=True,
        random_seed=42,
    )

    assert res.task_type == "classification"
    assert "accuracy" in res.train_cv_mean
    assert "f1" in res.train_cv_mean
    assert "recall" in res.train_cv_mean
    assert "pr_auc" in res.train_cv_mean

    # CV std exists and is non-negative
    assert res.train_cv_std["f1"] >= 0.0

    # Test scores exist
    assert "accuracy" in res.test_scores
    assert "f1" in res.test_scores

    # Imbalance guard fires on 85/15 ratio
    assert res.minority_share is not None
    assert res.minority_share < 0.20
    assert res.accuracy_reliable is False
    assert any("not reliable" in w.lower() for w in res.warnings)


def test_always_predict_majority_baseline(accident_df):
    """Gate 3: Always-predict-majority model shows ~85% accuracy and 0.0 minority recall."""
    split = split_dataset(accident_df, target="severe_accident", random_seed=42)
    res = evaluate_split(
        train_df=split.train_df,
        test_df=split.test_df,
        target="severe_accident",
        fast=True,
        random_seed=42,
    )

    baseline = res.majority_baseline
    assert baseline is not None
    assert abs(baseline["accuracy"] - 0.85) < 0.02
    assert baseline["recall"] == 0.0
    assert baseline["f1"] == 0.0


def test_is_significant_noise_detection():
    """Gate 3: Changes smaller than CV std are labelled 'within noise'."""
    before = EvalResult(
        task_type="classification",
        primary_metric="f1",
        train_cv_mean={"f1": 0.50, "accuracy": 0.85},
        train_cv_std={"f1": 0.04, "accuracy": 0.02},
        test_scores={"f1": 0.50, "accuracy": 0.85},
    )

    # After is +0.02, but std is 0.04 -> within noise
    after_small = EvalResult(
        task_type="classification",
        primary_metric="f1",
        train_cv_mean={"f1": 0.52, "accuracy": 0.86},
        train_cv_std={"f1": 0.04, "accuracy": 0.02},
        test_scores={"f1": 0.52, "accuracy": 0.86},
    )

    sig, label = is_significant("f1", before, after_small)
    assert sig is False
    assert label == "within noise"

    # After is +0.08, which exceeds std 0.04 -> improved
    after_large = EvalResult(
        task_type="classification",
        primary_metric="f1",
        train_cv_mean={"f1": 0.58, "accuracy": 0.89},
        train_cv_std={"f1": 0.04, "accuracy": 0.02},
        test_scores={"f1": 0.58, "accuracy": 0.89},
    )

    sig2, label2 = is_significant("f1", before, after_large)
    assert sig2 is True
    assert label2 == "improved"


def test_small_dataset_noise_warning():
    """Gate 3: Datasets with fewer than 500 rows produce noisy comparison warning."""
    df_small = pd.DataFrame({
        "feature": range(200),
        "target": [0] * 160 + [1] * 40,
    })
    split = split_dataset(df_small, target="target", random_seed=42)
    res = evaluate_split(split.train_df, split.test_df, target="target", fast=True, random_seed=42)

    assert any("< 500" in w or "fewer than 500" in w for w in res.warnings)


def test_split_order_demo_reveals_leakage(accident_df):
    """
    Gate 3: Planted check: oversampling before split produces higher test recall
    than split-first on the same data.
    """
    demo = run_split_order_demo(accident_df, target="severe_accident", random_seed=42)

    assert demo["leakage_detected"] is True
    flawed_rec = demo["flawed_oversample_before_split"]["recall"]
    honest_rec = demo["honest_split_first"]["recall"]

    # Flawed recall is artificially high (> 0.90) due to cloned instances in test set
    assert flawed_rec > honest_rec
    assert flawed_rec > 0.85
    assert len(demo["explanation"]) == 3


def test_compare_evaluations_summary():
    """compare_evaluations builds structured summary table with noise labels."""
    before = EvalResult(
        task_type="classification",
        primary_metric="f1",
        train_cv_mean={"f1": 0.40, "accuracy": 0.85},
        train_cv_std={"f1": 0.05, "accuracy": 0.02},
        test_scores={"f1": 0.40, "accuracy": 0.85},
    )
    after = EvalResult(
        task_type="classification",
        primary_metric="f1",
        train_cv_mean={"f1": 0.42, "accuracy": 0.86},
        train_cv_std={"f1": 0.05, "accuracy": 0.02},
        test_scores={"f1": 0.42, "accuracy": 0.86},
    )

    summary = compare_evaluations(before, after)
    assert summary.primary_metric == "f1"
    f1_comp = [m for m in summary.metrics if m.metric == "f1"][0]
    assert f1_comp.label == "within noise"
    assert "within CV noise" in summary.verdict


def test_regression_evaluation():
    """Continuous target produces R2, RMSE, and MAE."""
    np.random.seed(42)
    n = 600
    x = np.random.uniform(1, 50, size=n)
    y = x * 3.0 + np.random.normal(0, 2, size=n)
    df = pd.DataFrame({"x": x, "target": y})

    split = split_dataset(df, target="target", task_type="regression", random_seed=42)
    res = evaluate_split(split.train_df, split.test_df, target="target", task_type="regression", fast=True, random_seed=42)

    assert res.task_type == "regression"
    assert "r2" in res.train_cv_mean
    assert "rmse" in res.train_cv_mean
    assert "mae" in res.train_cv_mean
    assert res.train_cv_mean["r2"] > 0.80


@pytest.mark.parametrize("metric", ["mae", "rmse"])
def test_lower_regression_error_is_better(metric):
    before = EvalResult("regression", metric, {metric: 4.0}, {metric: 0.1}, {})
    after = EvalResult("regression", metric, {metric: 2.0}, {metric: 0.1}, {})
    assert is_significant(metric, before, after) == (True, "improved")
    assert is_significant(metric, after, before) == (True, "degraded")


def test_comparison_verdict_uses_primary_metric_delta():
    before = EvalResult("regression", "r2", {}, {}, {"r2": 0.1, "mae": 4.0})
    after = EvalResult("regression", "r2", {}, {}, {"r2": 0.3, "mae": 2.0})
    assert "+0.2000" in compare_evaluations(before, after).verdict


@pytest.mark.parametrize("column", ["entity", "timestamp"])
def test_sdk_evaluates_with_structured_folds(column):
    from doctor.api import DatasetDoctor

    frame = pd.DataFrame({
        "entity": np.repeat(range(12), 6),
        "timestamp": np.repeat(pd.date_range("2026-01-01", periods=12), 6),
        "feature": np.arange(72) % 5,
        "target": [0, 1] * 36,
    })
    doc = DatasetDoctor(frame, target="target", task_type="classification")
    options = {"group_column": column} if column == "entity" else {"time_column": column}
    train, test = doc.split(**options)
    assert "f1" in doc.evaluate(fast_mode=True).test_scores
    with pytest.raises(ValueError, match="disjoint groups|later test period"):
        evaluate_split(train, train, "target", fast=True, **options)


def test_remediation_refits_on_each_training_fold(monkeypatch):
    from doctor.base import Decision
    from doctor.issues.nulls.fix import NullFixer

    observed = []
    original = NullFixer.fit

    def capture(fixer, frame, decision):
        observed.append(set(frame.index))
        return original(fixer, frame, decision)

    monkeypatch.setattr(NullFixer, "fit", capture)
    frame = pd.DataFrame({"feature": [1.0, 2.0, np.nan, 4.0] * 20, "target": [0, 1] * 40})
    train, test = frame.iloc[:60], frame.iloc[60:]
    decisions = [Decision("nulls", "feature", "median", {}, "user")]
    evaluate_split(train, test, "target", fast=True, remediation_decisions=decisions)
    assert len(observed) == 6
    assert len({frozenset(rows) for rows in observed[:-1]}) == 5
    assert all(rows < set(train.index) for rows in observed[:-1])
    assert observed[-1] == set(train.index)


def test_evaluation_rejects_unsupported_task():
    frame = pd.DataFrame({"feature": range(10), "target": range(10)})
    with pytest.raises(ValueError, match="Unsupported task type"):
        evaluate_split(frame.iloc[:8], frame.iloc[8:], "target", task_type="unsupervised")


def test_remediation_excludes_outcome_and_preserves_training_only_resampling(monkeypatch):
    from doctor.base import Decision
    from doctor.issues.nulls.fix import NullFixer
    from doctor.issues.imbalance.fix import ImbalanceFixer

    original_null_fit = NullFixer.fit
    original_transform = ImbalanceFixer.transform
    imputer_features = []
    resampled = []

    def watch_fit(fixer, frame, decision):
        fitted = original_null_fit(fixer, frame, decision)
        imputer_features.append(fitted["feature_cols"])
        return fitted

    def watch_resample(fixer, frame, *args, is_test=False, **kwargs):
        transformed = original_transform(fixer, frame, *args, is_test=is_test, **kwargs)
        if is_test:
            pd.testing.assert_frame_equal(transformed, frame)
        else:
            resampled.append(len(transformed) > len(frame))
        return transformed

    monkeypatch.setattr(NullFixer, "fit", watch_fit)
    monkeypatch.setattr(ImbalanceFixer, "transform", watch_resample)
    frame = pd.DataFrame({
        "x": [np.nan, 2.0, 3.0, 4.0] * 20,
        "predictor": [0.1, 0.5, 0.4, 0.8] * 20,
        "target": [1, 0, 0, 0] * 20,
    })
    decisions = [
        Decision("nulls", "x", "knn", {"target_column": "misleading"}, "user"),
        Decision("imbalance", "target", "random_oversample", {}, "user"),
    ]
    evaluate_split(frame.iloc[:60], frame.iloc[60:], "target", fast=True,
                   remediation_decisions=decisions)
    assert imputer_features == [["predictor"]] * 6
    assert resampled == [True] * 6


def test_baseline_multiclass_scores_and_unseen_test_class():
    train = pd.DataFrame({"x": range(30), "target": [0, 0, 1, 1, 2] * 6})
    test = pd.DataFrame({"x": range(30, 36), "target": [0, 0, 1, 1, 2, 2]})
    result = evaluate_split(train, test, "target", fast=True, cv_folds=2)
    assert result.majority_baseline["recall"] == pytest.approx(1 / 3, abs=0.0001)
    assert result.majority_baseline["f1"] == pytest.approx(1 / 6, abs=0.0001)
    test.loc[35, "target"] = 3
    with pytest.raises(ValueError, match="target classes absent from training"):
        evaluate_split(train, test, "target", fast=True)


def test_grouped_classification_reduces_fold_count_and_keeps_groups_and_classes_intact():
    from doctor.evaluate import _structured_folds

    train = pd.DataFrame({
        "entity": np.repeat(range(6), [4, 6, 8, 5, 7, 9]),
        "target": np.repeat([0, 0, 0, 1, 1, 1], [4, 6, 8, 5, 7, 9]),
    })
    test = pd.DataFrame({"entity": [6, 7]})
    folds = _structured_folds(train, test, "entity", None, 5, labels=train.target.to_numpy())
    assert len(folds) == 3
    assert sorted(np.concatenate([validation for _, validation in folds])) == list(range(len(train)))
    for fit, validation in folds:
        assert set(train.entity.iloc[fit]).isdisjoint(train.entity.iloc[validation])
        assert set(train.target.iloc[fit]) == set(train.target.iloc[validation]) == {0, 1}


def test_grouped_evaluation_rejects_a_class_confined_to_one_training_group():
    train = pd.DataFrame({
        "entity": np.repeat(range(6), 5),
        "target": [0] * 25 + [1] * 5,
        "signal": range(30),
    })
    test = pd.DataFrame({"entity": [6, 7], "target": [0, 1], "signal": [6, 27]})
    with pytest.raises(ValueError, match="Each class needs independent groups"):
        evaluate_split(train, test, "target", group_column="entity", fast=True)
