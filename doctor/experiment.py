"""
Dataset Doctor: Multi-Model Experimentation & Comparison Engine (Phase 15).
Rules:
- Evaluates multiple model architectures against the same locked test split.
- Models: Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting.
- Multi-metric matrix: Accuracy, Balanced Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC.
- Overfitting Guard: Flags significant train vs test generalization gaps.
- Minority Metric Guard: Warns when high overall accuracy masks near-zero minority recall.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)
from doctor.evaluate import Preprocessor, optimal_n_jobs


@dataclass
class ModelResult:
    model_name: str
    model_family: str
    train_accuracy: float
    test_accuracy: float
    train_f1: float
    test_f1: float
    test_balanced_accuracy: float
    test_precision: float
    test_recall: float
    test_roc_auc: Optional[float]
    test_pr_auc: Optional[float]
    is_overfitting: bool
    accuracy_illusion_warning: bool
    fitted_model: Any = field(repr=False, default=None)
    test_r2: Optional[float] = None
    test_rmse: Optional[float] = None
    test_mae: Optional[float] = None


@dataclass
class ExperimentComparison:
    results: List[ModelResult]
    best_model_f1: str
    best_model_pr_auc: str
    best_overall_model: str
    has_accuracy_illusion: bool
    feature_columns: List[str]
    target_column: str
    task_type: str = "classification"
    preprocessor: Any = field(repr=False, default=None)


class MultiModelExperiment:
    """
    Trains and compares multiple model families on a clean, split dataset.
    """
    def __init__(
        self,
        random_seed: int = 42,
        categorical_encoding: str = "onehot",
        cyclical_dates: bool = False,
    ):
        self.random_seed = random_seed
        self.categorical_encoding = categorical_encoding
        self.cyclical_dates = cyclical_dates

    def _prepare_data(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str,
        task_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], int, Any, str, Preprocessor]:
        if not target_column or target_column not in train_df.columns or target_column not in test_df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")

        tr_clean = train_df.dropna(subset=[target_column])
        te_clean = test_df.dropna(subset=[target_column])
        if len(tr_clean) < 10 or len(te_clean) < 2:
            raise ValueError("Insufficient non-null target rows for multi-model training.")

        y_tr_series = tr_clean[target_column]
        y_te_series = te_clean[target_column]

        n_unique = int(y_tr_series.nunique())
        inferred_task = (task_type or "").lower()
        if inferred_task not in ("classification", "regression"):
            if n_unique > 20 and pd.api.types.is_numeric_dtype(y_tr_series):
                inferred_task = "regression"
            else:
                inferred_task = "classification"

        if inferred_task == "classification":
            if n_unique < 2:
                raise ValueError("At least 2 distinct target classes are required for classification comparison.")

            # Fit target mapping strictly on y_train (never inspect y_test during fit)
            if set(y_tr_series.unique()).issubset({0, 1, 0.0, 1.0}):
                y_train = y_tr_series.astype(int).values
                valid_test_mask = y_te_series.isin({0, 1, 0.0, 1.0}).values
                if not valid_test_mask.all():
                    raise ValueError("The test partition contains target classes absent from training.")
                y_test = y_te_series.astype(int).values
            else:
                le = LabelEncoder()
                le.fit(y_tr_series.astype(str))
                known_classes = set(le.classes_)
                valid_test_mask = y_te_series.astype(str).isin(known_classes).values
                if not valid_test_mask.all():
                    raise ValueError("The test partition contains target classes absent from training.")
                y_train = le.transform(y_tr_series.astype(str))
                y_test = le.transform(te_clean[target_column].astype(str))

            classes, counts = np.unique(y_train, return_counts=True)
            pos_label = int(classes[int(np.argmin(counts))])
            n_classes = int(len(classes))
        else:
            y_tr_num = pd.to_numeric(y_tr_series, errors="coerce")
            y_te_num = pd.to_numeric(y_te_series, errors="coerce")
            tr_clean = tr_clean.loc[y_tr_num.notna()]
            te_clean = te_clean.loc[y_te_num.notna()]
            if len(tr_clean) < 10 or len(te_clean) < 2:
                raise ValueError("Insufficient numeric non-null target rows for regression comparison.")
            y_train = y_tr_num.loc[tr_clean.index].astype(float).values
            y_test = y_te_num.loc[te_clean.index].astype(float).values
            pos_label = 1
            n_classes = 0

        X_train_raw = tr_clean.drop(columns=[target_column])
        X_test_raw = te_clean.drop(columns=[target_column])
        if X_train_raw.shape[1] == 0:
            raise ValueError("No feature columns remaining after dropping target.")

        prep = Preprocessor(
            max_categories=25,
            impute_strategy="median",
            categorical_encoding=self.categorical_encoding,
            cyclical_dates=self.cyclical_dates,
            random_seed=self.random_seed,
        )
        X_train_df = prep.fit_transform(X_train_raw, y=y_train)
        X_test_df = prep.transform(X_test_raw)

        return (
            X_train_df.values,
            y_train,
            X_test_df.values,
            y_test,
            prep.encoded_columns,
            n_classes,
            pos_label,
            inferred_task,
            prep,
        )

    def run_experiment(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str,
        task_type: Optional[str] = None,
        *,
        group_column: Optional[str] = None,
        time_column: Optional[str] = None,
    ) -> ExperimentComparison:
        from doctor.split import SplitConfig, split_dataset

        split_column = group_column or time_column
        if split_column:
            if (group_column and time_column) or split_column == target_column or any(
                split_column not in frame for frame in (train_df, test_df)
            ):
                raise ValueError("Provide one non-target split column in both partitions.")
            train_values, test_values = train_df[split_column], test_df[split_column]
            if time_column:
                train_values = pd.to_datetime(train_values, utc=True, errors="coerce")
                test_values = pd.to_datetime(test_values, utc=True, errors="coerce")
                overlaps = train_values.max() >= test_values.min()
            else:
                overlaps = not set(train_values).isdisjoint(test_values)
            if train_values.isna().any() or test_values.isna().any() or overlaps:
                raise ValueError("Final holdout violates the selected group or time boundary.")

        # Select the model family before scoring the final evaluation partition.
        labels = train_df[target_column].dropna() if target_column in train_df else pd.Series(dtype=float)
        if task_type is not None and task_type.lower() not in {"classification", "regression"}:
            raise ValueError("Unsupported task type. Choose classification or regression.")
        resolved = task_type.lower() if task_type else (
            "regression" if labels.nunique() > 20 and pd.api.types.is_numeric_dtype(labels)
            else "classification"
        )
        winners = ("Insufficient validation data",) * 3
        validation_rows = max(2, int(np.ceil(len(labels) * 0.2)))
        can_rank = len(labels) - validation_rows >= 10
        if resolved == "classification":
            counts = labels.value_counts()
            can_rank = (can_rank and len(counts) >= 2 and counts.min() >= 2
                        and len(counts) <= min(validation_rows, len(labels) - validation_rows))
        if can_rank:
            config = SplitConfig(random_state=self.random_seed, group_column=group_column, time_column=time_column)
            try:
                inner = split_dataset(train_df, target_column, resolved, config=config)
                fit = inner.train_df.drop(columns=split_column) if split_column else inner.train_df
                validation = inner.test_df.drop(columns=split_column) if split_column else inner.test_df
                selection = self._score_partition(fit, validation, target_column, resolved)
            except ValueError:
                if not split_column:
                    raise
                selection = None
        else:
            selection = None
        if selection is not None:
            if resolved == "regression":
                winner = max(selection.results, key=lambda r: r.test_r2).model_name
                winners = (winner, winner, winner)
            else:
                winners = (
                    max(selection.results, key=lambda r: r.test_f1).model_name,
                    max(selection.results, key=lambda r: r.test_pr_auc or 0.0).model_name,
                    max(selection.results, key=lambda r: 0.6 * r.test_f1 + 0.4 * (r.test_pr_auc or 0.0)).model_name,
                )

        if split_column:
            train_df = train_df.drop(columns=split_column)
            test_df = test_df.drop(columns=split_column)
        final = self._score_partition(train_df, test_df, target_column, resolved)
        final.best_model_f1, final.best_model_pr_auc, final.best_overall_model = winners
        return final

    def _score_partition(self, train_df, test_df, target_column, task_type):
        X_train, y_train, X_test, y_test, feat_cols, n_classes, pos_label, resolved_task, prep = self._prepare_data(
            train_df, test_df, target_column, task_type=task_type
        )
        n_jobs_val = optimal_n_jobs(len(X_train))

        if resolved_task == "regression":
            models = [
                ("Ridge Regression", "linear", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                ("Decision Tree Regressor", "tree", DecisionTreeRegressor(max_depth=6, random_state=self.random_seed)),
                ("Random Forest Regressor", "ensemble", RandomForestRegressor(n_estimators=50, max_depth=8, random_state=self.random_seed, n_jobs=n_jobs_val)),
                ("Gradient Boosting Regressor", "boosting", HistGradientBoostingRegressor(max_iter=60, random_state=self.random_seed)),
            ]
            results = []
            for name, family, model in models:
                model.fit(X_train, y_train)
                tr_pred = model.predict(X_train)
                te_pred = model.predict(X_test)
                train_r2 = float(r2_score(y_train, tr_pred))
                test_r2 = float(r2_score(y_test, te_pred))
                test_rmse = float(np.sqrt(mean_squared_error(y_test, te_pred)))
                test_mae = float(mean_absolute_error(y_test, te_pred))
                clamped_tr = max(0.0, min(1.0, train_r2))
                clamped_te = max(0.0, min(1.0, test_r2))
                is_overfit = bool((train_r2 - test_r2) > 0.20)

                results.append(ModelResult(
                    model_name=name,
                    model_family=family,
                    train_accuracy=clamped_tr,
                    test_accuracy=clamped_te,
                    train_f1=clamped_tr,
                    test_f1=clamped_te,
                    test_balanced_accuracy=clamped_te,
                    test_precision=clamped_te,
                    test_recall=clamped_te,
                    test_roc_auc=None,
                    test_pr_auc=None,
                    is_overfitting=is_overfit,
                    accuracy_illusion_warning=False,
                    fitted_model=model,
                    test_r2=round(test_r2, 4),
                    test_rmse=round(test_rmse, 4),
                    test_mae=round(test_mae, 4),
                ))

            return ExperimentComparison(
                results=results,
                best_model_f1="",
                best_model_pr_auc="",
                best_overall_model="",
                has_accuracy_illusion=False,
                feature_columns=feat_cols,
                target_column=target_column,
                task_type="regression",
                preprocessor=prep,
            )

        is_binary = (n_classes == 2)
        models = [
            ("Logistic Regression", "linear", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=self.random_seed))),
            ("Decision Tree", "tree", DecisionTreeClassifier(max_depth=5, random_state=self.random_seed)),
            ("Random Forest", "ensemble", RandomForestClassifier(n_estimators=50, max_depth=6, random_state=self.random_seed, n_jobs=n_jobs_val)),
            ("Gradient Boosting", "boosting", HistGradientBoostingClassifier(max_iter=60, random_state=self.random_seed)),
        ]

        results = []
        any_illusion = False

        for name, family, model in models:
            model.fit(X_train, y_train)

            train_preds = model.predict(X_train)
            test_preds = model.predict(X_test)

            train_acc = float(accuracy_score(y_train, train_preds))
            test_acc = float(accuracy_score(y_test, test_preds))

            if is_binary:
                train_f1 = float(f1_score(y_train, train_preds, pos_label=pos_label, zero_division=0))
                test_f1 = float(f1_score(y_test, test_preds, pos_label=pos_label, zero_division=0))
                test_prec = float(precision_score(y_test, test_preds, pos_label=pos_label, zero_division=0))
                test_rec = float(recall_score(y_test, test_preds, pos_label=pos_label, zero_division=0))
            else:
                train_f1 = float(f1_score(y_train, train_preds, average="weighted", zero_division=0))
                test_f1 = float(f1_score(y_test, test_preds, average="weighted", zero_division=0))
                test_prec = float(precision_score(y_test, test_preds, average="weighted", zero_division=0))
                test_rec = float(recall_score(y_test, test_preds, average="weighted", zero_division=0))

            test_bal_acc = float(balanced_accuracy_score(y_test, test_preds))

            test_roc_auc = None
            test_pr_auc = None
            if hasattr(model, "predict_proba"):
                try:
                    probs_mat = model.predict_proba(X_test)
                    if is_binary and pos_label in model.classes_:
                        pos_col = list(model.classes_).index(pos_label)
                        probs = probs_mat[:, pos_col]
                        y_true_bin = (y_test == pos_label).astype(int)
                        test_roc_auc = float(roc_auc_score(y_true_bin, probs))
                        test_pr_auc = float(average_precision_score(y_true_bin, probs))
                    elif not is_binary and len(model.classes_) > 2:
                        y_bin = label_binarize(y_test, classes=model.classes_)
                        if y_bin.shape[1] == probs_mat.shape[1]:
                            test_roc_auc = float(roc_auc_score(y_bin, probs_mat, average="weighted", multi_class="ovr"))
                            test_pr_auc = float(average_precision_score(y_bin, probs_mat, average="weighted"))
                except Exception:
                    pass

            is_overfit = bool((train_f1 - test_f1 > 0.18) or (train_acc - test_acc > 0.15))
            illusion = bool((test_acc >= 0.85 and test_rec <= 0.50) or (test_acc - test_bal_acc >= 0.15))
            if illusion:
                any_illusion = True

            results.append(ModelResult(
                model_name=name,
                model_family=family,
                train_accuracy=train_acc,
                test_accuracy=test_acc,
                train_f1=train_f1,
                test_f1=test_f1,
                test_balanced_accuracy=test_bal_acc,
                test_precision=test_prec,
                test_recall=test_rec,
                test_roc_auc=test_roc_auc,
                test_pr_auc=test_pr_auc,
                is_overfitting=is_overfit,
                accuracy_illusion_warning=illusion,
                fitted_model=model,
            ))

        return ExperimentComparison(
            results=results,
            best_model_f1="",
            best_model_pr_auc="",
            best_overall_model="",
            has_accuracy_illusion=any_illusion,
            feature_columns=feat_cols,
            target_column=target_column,
            task_type="classification",
            preprocessor=prep,
        )
