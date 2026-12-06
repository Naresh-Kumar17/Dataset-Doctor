"""
Dataset Doctor: Fixed Model Evaluation & Noise Estimation Engine.
Rules:
- Fixed Model: RandomForest (200 trees, fixed seed; fast mode with fewer trees for advisor checks).
- Preprocessing: Self-contained preprocessing learns values ONLY from train (median for numerics,
  one-hot encoding for categoricals).
- Cross-Validation: 5-fold Stratified CV on TRAIN only (reports mean and std for noise estimation).
- Final Test: Single honest evaluation on the untouched TEST set.
- Metrics: Accuracy, Precision, Recall, F1 (minority class for imbalanced problems), and PR-AUC.
- Imbalance Guard: If minority class < 20%, accuracy is flagged as "not reliable here".
- Noise Guard: is_significant() checks whether a score delta exceeds the CV standard deviation.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold, KFold, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    auc,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)


@dataclass
class EvalResult:
    """Encapsulates the complete evaluation result including CV and test scores."""
    task_type: Literal["classification", "regression"]
    primary_metric: str
    train_cv_mean: Dict[str, float]
    train_cv_std: Dict[str, float]
    test_scores: Dict[str, float]
    minority_share: Optional[float] = None
    minority_label: Optional[Any] = None
    accuracy_reliable: bool = True
    warnings: List[str] = field(default_factory=list)
    majority_baseline: Optional[Dict[str, float]] = None


def optimal_n_jobs(n_rows: int) -> int:
    """Uses single-thread execution for <15k rows to eliminate Windows joblib worker spawn lag."""
    return -1 if n_rows >= 15000 else 1


class Preprocessor:
    """
    Leak-free preprocessor. Fits transformations strictly on train and applies them
    identically to train, validation, or test data without unseen-category collision.
    Supports one-hot, frequency, CV-smoothed target, and hybrid auto categorical encodings,
    as well as optional cyclical datetime transforms.
    """
    def __init__(
        self,
        max_categories: Optional[int] = None,
        impute_strategy: str = "median",
        reserve_unknown: bool = True,
        categorical_encoding: str = "onehot",
        cyclical_dates: bool = False,
        random_seed: int = 42,
    ):
        self.max_categories = max_categories
        self.impute_strategy = impute_strategy
        self.reserve_unknown = reserve_unknown
        self.categorical_encoding = categorical_encoding
        self.cyclical_dates = cyclical_dates
        self.random_seed = random_seed
        self.numeric_medians: Dict[str, float] = {}
        self.datetime_cols: List[str] = []
        self.datetime_medians: Dict[str, float] = {}
        self.categorical_cols: List[str] = []
        self.onehot_cols: List[str] = []
        self.freq_cols: List[str] = []
        self.target_encoded_cols: List[str] = []
        self.freq_maps: Dict[str, Dict[str, float]] = {}
        self.target_encoder: Any = None
        self.target_encoded_names: List[str] = []
        self.top_categories: Dict[str, List[str]] = {}
        self.known_categories: Dict[str, List[str]] = {}
        self.numeric_cols: List[str] = []
        self.encoded_columns: List[str] = []

    def _expand_datetime_col(self, s: pd.Series, col: str) -> Dict[str, pd.Series]:
        dt = pd.to_datetime(s, errors="coerce")
        month = dt.dt.month.astype(float)
        dow = dt.dt.dayofweek.astype(float)
        parts: Dict[str, pd.Series] = {
            f"{col}__year": dt.dt.year.astype(float),
            f"{col}__month": month,
            f"{col}__day": dt.dt.day.astype(float),
            f"{col}__dayofweek": dow,
        }
        if self.cyclical_dates:
            parts[f"{col}__month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
            parts[f"{col}__month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
            parts[f"{col}__dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
            parts[f"{col}__dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        return parts

    def fit_transform(self, X: pd.DataFrame, y: Optional[Any] = None) -> pd.DataFrame:
        X_df = X.copy()
        if X_df.shape[1] == 0:
            self.encoded_columns = []
            return X_df

        self.datetime_cols = [
            c for c in X_df.columns
            if pd.api.types.is_datetime64_any_dtype(X_df[c])
        ]
        self.numeric_cols = [
            c for c in X_df.columns
            if c not in self.datetime_cols
            and pd.api.types.is_numeric_dtype(X_df[c])
            and not pd.api.types.is_bool_dtype(X_df[c])
        ]
        self.categorical_cols = [
            c for c in X_df.columns
            if c not in self.datetime_cols and c not in self.numeric_cols
        ]

        # 1. Learn medians / zero-fills on numeric columns safely
        self.numeric_medians = {}
        for col in self.numeric_cols:
            s_num = pd.to_numeric(X_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if self.impute_strategy == "median":
                clean = s_num.dropna()
                med = float(clean.median()) if not clean.empty else 0.0
                if pd.isna(med) or np.isinf(med):
                    med = 0.0
            else:
                med = 0.0
            self.numeric_medians[col] = med
            X_df[col] = s_num.fillna(med).astype(float)

        # 2. Expand datetime columns into numeric calendar components
        self.datetime_medians = {}
        for col in self.datetime_cols:
            parts = self._expand_datetime_col(X_df[col], col)
            X_df = X_df.drop(columns=[col])
            for part_name, part_series in parts.items():
                clean = part_series.dropna()
                med = float(clean.median()) if (self.impute_strategy == "median" and not clean.empty) else 0.0
                if pd.isna(med) or np.isinf(med):
                    med = 0.0
                self.datetime_medians[part_name] = med
                X_df[part_name] = part_series.fillna(med).astype(float)

        # 3. Assign categorical encoding channels strictly on training distribution
        self.onehot_cols = []
        self.freq_cols = []
        self.target_encoded_cols = []
        self.freq_maps = {}
        self.target_encoder = None
        self.target_encoded_names = []
        self.top_categories = {}
        self.known_categories = {}

        strategy = (self.categorical_encoding or "onehot").lower()
        can_target_encode = (y is not None) and (len(X_df) >= 20)
        card_cutoff = self.max_categories or 20

        for col in self.categorical_cols:
            s_cat = X_df[col].fillna("__MISSING__").astype(str)
            n_uniq = int(s_cat.nunique())
            if strategy == "frequency":
                self.freq_cols.append(col)
            elif strategy == "target":
                if can_target_encode:
                    self.target_encoded_cols.append(col)
                else:
                    self.freq_cols.append(col)
            elif strategy == "auto":
                if n_uniq > card_cutoff:
                    if can_target_encode:
                        self.target_encoded_cols.append(col)
                    else:
                        self.freq_cols.append(col)
                else:
                    self.onehot_cols.append(col)
            else:
                self.onehot_cols.append(col)

        for col in self.freq_cols:
            s_cat = X_df[col].fillna("__MISSING__").astype(str)
            vc = s_cat.value_counts(normalize=True)
            fmap = {str(k): float(v) for k, v in vc.items()}
            self.freq_maps[col] = fmap
            X_df = X_df.drop(columns=[col])
            X_df[f"{col}__freq"] = s_cat.map(fmap).fillna(0.0).astype(float)

        if self.target_encoded_cols and can_target_encode:
            from sklearn import __version__ as sklearn_version
            from sklearn.preprocessing import TargetEncoder
            y_arr = np.asarray(y)
            if pd.api.types.is_numeric_dtype(pd.Series(y_arr)) and pd.Series(y_arr).nunique() > 20:
                target_type = "continuous"
            elif pd.Series(y_arr).nunique() == 2:
                target_type = "binary"
            else:
                target_type = "multiclass"

            te_in = pd.DataFrame({
                col: X_df[col].fillna("__MISSING__").astype(str)
                for col in self.target_encoded_cols
            })
            n_cv = min(5, max(2, len(X_df) // 4))
            if target_type in ("binary", "multiclass"):
                _, counts = np.unique(y_arr, return_counts=True)
                n_cv = min(n_cv, max(2, int(counts.min())))
                splitter = StratifiedKFold
            else:
                splitter = KFold
            if tuple(map(int, sklearn_version.split(".")[:2])) >= (1, 9):
                cv_options = {"cv": splitter(n_splits=n_cv, shuffle=True, random_state=self.random_seed)}
            else:
                cv_options = {"cv": n_cv, "shuffle": True, "random_state": self.random_seed}
            te = TargetEncoder(
                smooth="auto",
                target_type=target_type,
                **cv_options,
            )
            te_mat = te.fit_transform(te_in, y_arr)
            if target_type == "multiclass" and hasattr(te, "classes_"):
                out_names = [
                    f"{c}__te_{cls_idx}"
                    for c in self.target_encoded_cols
                    for cls_idx in range(len(te.classes_))
                ]
            else:
                out_names = [f"{c}__te" for c in self.target_encoded_cols]
            self.target_encoder = te
            self.target_encoded_names = out_names
            X_df = X_df.drop(columns=self.target_encoded_cols)
            for idx_col, out_name in enumerate(out_names):
                X_df[out_name] = te_mat[:, idx_col].astype(float)

        for col in self.onehot_cols:
            s_cat = X_df[col].fillna("__MISSING__").astype(str)
            if self.max_categories is not None and s_cat.nunique() > self.max_categories:
                known = [str(v) for v in s_cat.value_counts().nlargest(self.max_categories).index.tolist() if str(v) != "__OTHER__"]
                self.top_categories[col] = known
            else:
                known = sorted([str(v) for v in s_cat.unique() if str(v) != "__OTHER__"])
            self.known_categories[col] = known
            if self.reserve_unknown:
                s_mapped = s_cat.where(s_cat.isin(known), "__OTHER__")
                X_df[col] = pd.Categorical(s_mapped, categories=["__OTHER__"] + known)
            elif col in self.top_categories:
                X_df[col] = s_cat.where(s_cat.isin(self.top_categories[col]), "__OTHER__")
            else:
                X_df[col] = s_cat

        # 4. One-hot encode low-cardinality categoricals
        if self.onehot_cols:
            X_encoded = pd.get_dummies(X_df, columns=self.onehot_cols, drop_first=True, dtype=float)
        else:
            X_encoded = X_df

        X_encoded = X_encoded.fillna(0.0)
        self.encoded_columns = list(X_encoded.columns)
        return X_encoded

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X.copy()
        if not self.encoded_columns:
            return pd.DataFrame(index=X_df.index)

        # 1. Apply learned numeric imputation
        for col in self.numeric_cols:
            med = self.numeric_medians.get(col, 0.0)
            if col in X_df.columns:
                s_num = pd.to_numeric(X_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                X_df[col] = s_num.fillna(med).astype(float)
            else:
                X_df[col] = med

        # 2. Apply learned datetime decomposition
        dt_part_cols: List[str] = []
        for col in self.datetime_cols:
            src = X_df[col] if col in X_df.columns else pd.Series(pd.NaT, index=X_df.index)
            parts = self._expand_datetime_col(src, col)
            if col in X_df.columns:
                X_df = X_df.drop(columns=[col])
            for part_name, part_series in parts.items():
                med = self.datetime_medians.get(part_name, 0.0)
                X_df[part_name] = part_series.fillna(med).astype(float)
                dt_part_cols.append(part_name)

        # 3a. Frequency-encoded columns
        freq_out_cols: List[str] = []
        for col in self.freq_cols:
            fmap = self.freq_maps.get(col, {})
            if col in X_df.columns:
                s_cat = X_df[col].fillna("__MISSING__").astype(str)
                X_df = X_df.drop(columns=[col])
            else:
                s_cat = pd.Series("__MISSING__", index=X_df.index)
            out_name = f"{col}__freq"
            X_df[out_name] = s_cat.map(fmap).fillna(0.0).astype(float)
            freq_out_cols.append(out_name)

        # 3b. Target-encoded columns
        te_out_cols: List[str] = []
        if self.target_encoded_cols and self.target_encoder is not None:
            te_in = pd.DataFrame({
                col: (
                    X_df[col].fillna("__MISSING__").astype(str)
                    if col in X_df.columns
                    else pd.Series("__MISSING__", index=X_df.index)
                )
                for col in self.target_encoded_cols
            })
            te_mat = self.target_encoder.transform(te_in)
            for col in self.target_encoded_cols:
                if col in X_df.columns:
                    X_df = X_df.drop(columns=[col])
            for idx_col, out_name in enumerate(self.target_encoded_names):
                X_df[out_name] = te_mat[:, idx_col].astype(float)
                te_out_cols.append(out_name)

        # 3c. One-hot categorical normalization and explicit unknown mapping
        for col in self.onehot_cols:
            known = self.known_categories.get(col, self.top_categories.get(col, []))
            if col in X_df.columns:
                s_cat = X_df[col].fillna("__MISSING__").astype(str)
            else:
                s_cat = pd.Series("__MISSING__", index=X_df.index)
            if self.reserve_unknown:
                s_mapped = s_cat.where(s_cat.isin(known), "__OTHER__")
                X_df[col] = pd.Categorical(s_mapped, categories=["__OTHER__"] + known)
            elif col in self.top_categories:
                X_df[col] = s_cat.where(s_cat.isin(self.top_categories[col]), "__OTHER__")
            else:
                X_df[col] = s_cat

        ordered_base = self.numeric_cols + dt_part_cols + freq_out_cols + te_out_cols + self.onehot_cols
        if self.onehot_cols:
            X_encoded = pd.get_dummies(X_df[ordered_base], columns=self.onehot_cols, drop_first=True, dtype=float)
        else:
            X_encoded = X_df[ordered_base]

        # Align columns cleanly (fill missing engineered cols with 0.0)
        X_aligned = X_encoded.reindex(columns=self.encoded_columns, fill_value=0.0).fillna(0.0)
        return X_aligned


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    pos_label: Any,
    classes: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Computes classification metrics safely for both binary and multiclass targets."""
    acc = float(accuracy_score(y_true, y_pred))
    unique_true = np.unique(y_true)
    is_multiclass = (classes is not None and len(classes) > 2) or len(unique_true) > 2

    if is_multiclass:
        prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        pr_auc_score = 0.0
        if y_prob is not None and y_prob.ndim == 2 and classes is not None:
            try:
                from sklearn.metrics import average_precision_score
                from sklearn.preprocessing import label_binarize
                y_bin = label_binarize(y_true, classes=classes)
                if y_bin.shape[1] == y_prob.shape[1]:
                    pr_auc_score = float(average_precision_score(y_bin, y_prob, average="weighted"))
            except Exception:
                pr_auc_score = 0.0
    else:
        prec = float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
        rec = float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
        pr_auc_score = 0.0
        if y_prob is not None:
            try:
                prob_1d = y_prob[:, 1] if (y_prob.ndim == 2 and y_prob.shape[1] > 1) else y_prob
                prec_arr, rec_arr, _ = precision_recall_curve(y_true == pos_label, prob_1d)
                pr_auc_score = float(auc(rec_arr, prec_arr))
            except Exception:
                pr_auc_score = 0.0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc_score, 4),
    }


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes standard evaluation metrics for regression."""
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }


def _structured_folds(train, test, group_column, time_column, count, *, labels=None, seed=42):
    if group_column:
        groups = train[group_column]
        test_groups = test[group_column]
        if groups.isna().any() or test_groups.isna().any() or set(groups) & set(test_groups):
            raise ValueError("Evaluation requires complete and disjoint groups.")
        count = min(count, groups.nunique())
        if count < 2:
            raise ValueError("Group validation requires at least two training groups.")
        if labels is None:
            return list(GroupKFold(n_splits=count).split(train, groups=groups))

        groups_per_class = pd.DataFrame({"group": groups.to_numpy(), "label": labels})
        class_count = groups_per_class["label"].nunique()
        count = min(count, groups_per_class.groupby("label")["group"].nunique().min())
        for n_splits in range(count, 1, -1):
            splitters = (
                StratifiedGroupKFold(n_splits=n_splits),
                StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed),
                GroupKFold(n_splits=n_splits),
            )
            for splitter in splitters:
                folds = list(splitter.split(train, labels, groups=groups))
                if all(len(np.unique(labels[validation])) == class_count for _, validation in folds):
                    return folds
        raise ValueError("Could not make grouped validation folds containing every class. Each class needs independent groups in both training and validation.")

    times = pd.to_datetime(train[time_column], errors="coerce", utc=True)
    future = pd.to_datetime(test[time_column], errors="coerce", utc=True)
    if times.isna().any() or future.isna().any() or times.max() >= future.min():
        raise ValueError("Evaluation requires valid timestamps and a strictly later test period.")
    distinct = times.sort_values().unique()
    count = min(count, len(distinct) - 1)
    if count < 2:
        raise ValueError("Chronological validation requires at least three distinct training times.")
    return [
        (np.flatnonzero(times.isin(distinct[fit])), np.flatnonzero(times.isin(distinct[validate])))
        for fit, validate in TimeSeriesSplit(n_splits=count).split(distinct)
    ]


def evaluate_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    task_type: Literal["classification", "regression"] = "classification",
    fast: bool = False,
    random_seed: int = 42,
    cv_folds: int = 5,
    *,
    group_column: Optional[str] = None,
    time_column: Optional[str] = None,
    remediation_decisions: Optional[list] = None,
) -> EvalResult:
    """
    Evaluates a dataset split using fixed Random Forest models with 5-fold CV on train
    and a final test score on the untouched test partition.
    """
    task_type = task_type.lower() if isinstance(task_type, str) else task_type
    if task_type not in {"classification", "regression"}:
        raise ValueError("Unsupported task type. Choose classification or regression.")
    if target not in train_df or target not in test_df:
        raise ValueError("Target column must be present in both evaluation partitions.")

    warnings: List[str] = []
    train_clean = train_df.dropna(subset=[target])
    test_clean = test_df.dropna(subset=[target])
    if len(train_clean) < 5 or len(test_clean) == 0:
        raise ValueError("Insufficient non-null target rows for evaluation.")

    total_rows = len(train_clean) + len(test_clean)
    if total_rows < 500:
        warnings.append(f"Dataset has {total_rows} rows (< 500). Comparisons may be noisy.")

    X_train_raw = train_clean.drop(columns=[target])
    y_train_raw = train_clean[target].values
    X_test_raw = test_clean.drop(columns=[target])
    y_test_raw = test_clean[target].values

    if X_train_raw.shape[1] == 0:
        raise ValueError("No feature columns available for evaluation.")

    structured = None
    if group_column or time_column:
        column = group_column or time_column
        if (group_column and time_column) or column == target or column not in train_clean or column not in test_clean:
            raise ValueError("Provide one non-target validation column present in both partitions.")
        structured = _structured_folds(
            train_clean, test_clean, group_column, time_column, cv_folds,
            labels=y_train_raw if task_type == "classification" else None,
            seed=random_seed,
        )
        if group_column and len(structured) < cv_folds:
            warnings.append(f"Grouped validation used {len(structured)} folds instead of {cv_folds}.")
        X_train_raw = X_train_raw.drop(columns=column)
        X_test_raw = X_test_raw.drop(columns=column)
        if X_train_raw.shape[1] == 0:
            raise ValueError("No features remain after excluding the split column.")
        if task_type == "classification" and any(len(np.unique(y_train_raw[fit])) < 2 for fit, _ in structured):
            raise ValueError("Each structured classification training fold must contain at least two classes.")
        if task_type == "regression" and any(len(validate) < 2 for _, validate in structured):
            raise ValueError("Each structured regression validation fold needs at least two rows.")

    def prepare_pair(fit, held_out):
        if remediation_decisions:
            from doctor.pipeline import RemediationPipeline

            pipeline = RemediationPipeline()
            from dataclasses import replace

            for decision in remediation_decisions:
                imbalance = decision.issue_id.startswith("imbalance")
                if decision.column == target and not imbalance:
                    raise ValueError("Evaluation remediation cannot transform the target.")
                if decision.issue_id.startswith("null") and decision.option_id in {"knn", "iterative"}:
                    decision = replace(decision, params={**decision.params, "target_column": target})
                if decision.issue_id.startswith("outlier") and decision.column == "__multivariate__":
                    params = {key: value for key, value in decision.params.items() if key not in {"drop_indices", "row_indices"}}
                    decision = replace(decision, params={**params, "target_column": target})
                pipeline.record_decision(decision, fit)
            fit = pipeline.transform(fit)
            held_out_clean = pipeline.transform(held_out, is_test=True)
            if not held_out_clean[target].equals(held_out[target]):
                raise ValueError("Evaluation remediation changed held-out targets.")
            held_out = held_out_clean
        return (
            fit.drop(columns=[target, group_column or time_column], errors="ignore"),
            fit[target].values,
            held_out.drop(columns=[target, group_column or time_column], errors="ignore"),
            held_out[target].values,
        )

    if remediation_decisions:
        warnings.append("Remediation parameters are refitted in each fold. If decisions were chosen using all training rows, cross-validation can still favor those decisions.")

    n_trees = 50 if fast else 200
    n_jobs_val = optimal_n_jobs(len(train_clean))
    max_cat = 50 if fast else 100

    if task_type == "classification":
        # 1. Analyze class balance and minority class
        unique_classes, counts = np.unique(y_train_raw, return_counts=True)
        if len(unique_classes) < 2:
            raise ValueError("Classification requires at least two training classes.")
        if not set(y_test_raw).issubset(unique_classes):
            raise ValueError("The test partition contains target classes absent from training.")
        minority_idx = int(np.argmin(counts))
        minority_label = unique_classes[minority_idx]
        minority_share = float(counts[minority_idx] / len(y_train_raw))

        accuracy_reliable = minority_share >= 0.20
        primary_metric = "f1"
        if not accuracy_reliable:
            warnings.append(
                f"Imbalanced target: minority class is {minority_share * 100:.1f}% (< 20%). "
                "Accuracy is NOT reliable here; use minority F1 and Recall."
            )

        # 2. Majority class baseline calculation
        majority_idx = int(np.argmax(counts))
        majority_label = unique_classes[majority_idx]
        y_maj_pred = np.full_like(y_test_raw, fill_value=majority_label)
        majority_baseline = _compute_classification_metrics(
            y_test_raw, y_maj_pred, None, minority_label, unique_classes,
        )

        # 3. 5-Fold Stratified Cross-Validation on TRAIN
        min_class_samples = int(np.min(counts))
        actual_splits = min(cv_folds, min_class_samples)
        if actual_splits < 2:
            actual_splits = 2

        skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_seed)
        fold_metrics: List[Dict[str, float]] = []

        for train_fold_idx, val_fold_idx in (structured or skf.split(X_train_raw, y_train_raw)):
            X_tr, y_tr, X_val, y_val = prepare_pair(
                train_clean.iloc[train_fold_idx], train_clean.iloc[val_fold_idx]
            )

            prep = Preprocessor(max_categories=max_cat)
            X_tr_enc = prep.fit_transform(X_tr)
            X_val_enc = prep.transform(X_val)

            clf = RandomForestClassifier(n_estimators=n_trees, random_state=random_seed, n_jobs=n_jobs_val)
            clf.fit(X_tr_enc, y_tr)
            y_pred = clf.predict(X_val_enc)

            y_prob = None
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_val_enc)
                if len(unique_classes) > 2:
                    y_prob = probs
                elif minority_label in clf.classes_:
                    pos_col = list(clf.classes_).index(minority_label)
                    y_prob = probs[:, pos_col]

            metrics = _compute_classification_metrics(
                y_val,
                y_pred,
                y_prob,
                pos_label=minority_label,
                classes=clf.classes_ if len(unique_classes) > 2 else None,
            )
            fold_metrics.append(metrics)

        # Calculate CV mean and std
        train_cv_mean = {}
        train_cv_std = {}
        metric_keys = ["accuracy", "precision", "recall", "f1", "pr_auc"]
        for k in metric_keys:
            vals = [fm[k] for fm in fold_metrics]
            train_cv_mean[k] = round(float(np.mean(vals)), 4)
            train_cv_std[k] = round(float(np.std(vals)), 4)

        # 4. Final Untouched Test Evaluation
        full_prep = Preprocessor(max_categories=max_cat)
        final_train, final_y, final_test, _ = prepare_pair(train_clean, test_clean)
        X_train_full = full_prep.fit_transform(final_train)
        X_test_full = full_prep.transform(final_test)

        final_clf = RandomForestClassifier(n_estimators=n_trees, random_state=random_seed, n_jobs=n_jobs_val)
        final_clf.fit(X_train_full, final_y)
        y_test_pred = final_clf.predict(X_test_full)

        y_test_prob = None
        if hasattr(final_clf, "predict_proba"):
            probs = final_clf.predict_proba(X_test_full)
            if len(unique_classes) > 2:
                y_test_prob = probs
            elif minority_label in final_clf.classes_:
                pos_col = list(final_clf.classes_).index(minority_label)
                y_test_prob = probs[:, pos_col]

        test_scores = _compute_classification_metrics(
            y_test_raw,
            y_test_pred,
            y_test_prob,
            pos_label=minority_label,
            classes=final_clf.classes_ if len(unique_classes) > 2 else None,
        )

        return EvalResult(
            task_type="classification",
            primary_metric=primary_metric,
            train_cv_mean=train_cv_mean,
            train_cv_std=train_cv_std,
            test_scores=test_scores,
            minority_share=minority_share,
            minority_label=minority_label,
            accuracy_reliable=accuracy_reliable,
            warnings=warnings,
            majority_baseline=majority_baseline,
        )

    else:
        # Regression task
        primary_metric = "r2"
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
        fold_metrics = []

        for train_fold_idx, val_fold_idx in (structured or kf.split(X_train_raw, y_train_raw)):
            X_tr, y_tr, X_val, y_val = prepare_pair(
                train_clean.iloc[train_fold_idx], train_clean.iloc[val_fold_idx]
            )

            prep = Preprocessor(max_categories=max_cat)
            X_tr_enc = prep.fit_transform(X_tr)
            X_val_enc = prep.transform(X_val)

            reg = RandomForestRegressor(n_estimators=n_trees, random_state=random_seed, n_jobs=n_jobs_val)
            reg.fit(X_tr_enc, y_tr)
            y_pred = reg.predict(X_val_enc)

            metrics = _compute_regression_metrics(y_val, y_pred)
            fold_metrics.append(metrics)

        train_cv_mean = {}
        train_cv_std = {}
        metric_keys = ["r2", "rmse", "mae"]
        for k in metric_keys:
            vals = [fm[k] for fm in fold_metrics]
            train_cv_mean[k] = round(float(np.mean(vals)), 4)
            train_cv_std[k] = round(float(np.std(vals)), 4)

        # Untouched test evaluation
        full_prep = Preprocessor(max_categories=max_cat)
        final_train, final_y, final_test, _ = prepare_pair(train_clean, test_clean)
        X_train_full = full_prep.fit_transform(final_train)
        X_test_full = full_prep.transform(final_test)

        final_reg = RandomForestRegressor(n_estimators=n_trees, random_state=random_seed, n_jobs=n_jobs_val)
        final_reg.fit(X_train_full, final_y)
        y_test_pred = final_reg.predict(X_test_full)
        test_scores = _compute_regression_metrics(y_test_raw, y_test_pred)

        return EvalResult(
            task_type="regression",
            primary_metric=primary_metric,
            train_cv_mean=train_cv_mean,
            train_cv_std=train_cv_std,
            test_scores=test_scores,
            accuracy_reliable=True,
            warnings=warnings,
        )


def is_significant(
    metric: str,
    before_result: EvalResult,
    after_result: EvalResult,
    prefer_test: bool = False,
) -> Tuple[bool, str]:
    """
    Applies a descriptive threshold based on baseline fold variability.
    A change smaller than the CV standard deviation is classified as "within noise".
    """
    if prefer_test:
        before_score = before_result.test_scores.get(metric, before_result.train_cv_mean.get(metric, 0.0))
        after_score = after_result.test_scores.get(metric, after_result.train_cv_mean.get(metric, 0.0))
    else:
        before_score = before_result.train_cv_mean.get(metric, before_result.test_scores.get(metric, 0.0))
        after_score = after_result.train_cv_mean.get(metric, after_result.test_scores.get(metric, 0.0))
    std = before_result.train_cv_std.get(metric, 0.0)

    delta = after_score - before_score
    if metric in {"rmse", "mae"}:
        delta = -delta
    if abs(delta) <= std or abs(delta) < 1e-4:
        return False, "within noise"
    elif delta > 0:
        return True, "improved"
    else:
        return True, "degraded"


# Alias for programmatic SDK
evaluate_model = evaluate_split
