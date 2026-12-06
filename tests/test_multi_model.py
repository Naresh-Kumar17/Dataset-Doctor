"""
Unit tests for Phase 15: Multi-Model Experimentation & Comparison.
"""
import numpy as np
import pandas as pd
from doctor.experiment import MultiModelExperiment


def test_multi_model_experiment_run():
    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        "num1": np.random.randn(n),
        "num2": np.random.randn(n),
        "cat1": np.random.choice(["A", "B"], size=n),
        "target": np.random.choice([0, 1], p=[0.7, 0.3], size=n),
    })

    train_df = df.iloc[:140].copy()
    test_df = df.iloc[140:].copy()
    orig_test_len = len(test_df)
    orig_test_dist = test_df["target"].value_counts().to_dict()

    experimenter = MultiModelExperiment(random_seed=42)
    res = experimenter.run_experiment(train_df, test_df, target_column="target")

    # Evaluates 4 model architectures
    assert len(res.results) == 4
    model_names = {r.model_name for r in res.results}
    assert model_names == {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"}

    # Metrics computed
    for r in res.results:
        assert 0.0 <= r.train_accuracy <= 1.0
        assert 0.0 <= r.test_accuracy <= 1.0
        assert 0.0 <= r.test_f1 <= 1.0
        assert 0.0 <= r.test_balanced_accuracy <= 1.0

    # Best model picked
    assert res.best_model_f1 in model_names
    assert res.best_overall_model in model_names

    # Test set strictly unchanged
    assert len(test_df) == orig_test_len
    assert test_df["target"].value_counts().to_dict() == orig_test_dist


def test_model_selection_ignores_final_test_outcomes():
    rng = np.random.default_rng(42)
    x = rng.normal(size=120)
    df = pd.DataFrame({"x": x, "target": (x > 0).astype(int)})
    train, test = df.iloc[:90], df.iloc[90:]
    experiment = MultiModelExperiment()
    original = experiment.run_experiment(train, test, "target")
    flipped = experiment.run_experiment(train, test.assign(target=1 - test.target), "target")
    assert original.best_overall_model == flipped.best_overall_model
    assert original.results[0].test_accuracy != flipped.results[0].test_accuracy


def test_multi_model_rejects_unseen_test_labels():
    import pytest

    train = pd.DataFrame({"feature": range(12), "target": [0, 1] * 6})
    test = pd.DataFrame({"feature": [13, 14, 15], "target": [0, 1, 2]})
    with pytest.raises(ValueError, match="target classes absent from training"):
        MultiModelExperiment().run_experiment(train, test, "target")
