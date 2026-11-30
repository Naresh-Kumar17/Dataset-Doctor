"""
Dataset Doctor: Model Error Analysis & Subgroup Diagnostics (Phase 16).
Rules:
- Confusion matrix and error rate calculations derived strictly from model predictions on test partition.
- Isolates top high-confidence prediction errors (False Positives and False Negatives) with original context.
- Slicing / Subgroup analysis: Identifies blind spots where error rate is disproportionately high (> 1.5x average).
- Confidence separation analysis: Measures calibration gap between correct predictions and errors.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from doctor.evaluate import Preprocessor


@dataclass
class SliceError:
    feature: str
    slice_value: str
    sample_count: int
    error_count: int
    error_rate: float
    is_blind_spot: bool


@dataclass
class ErrorProfile:
    total_samples: int
    total_errors: int
    overall_error_rate: float
    tp: int
    fp: int
    tn: int
    fn: int
    false_positive_rate: float
    false_negative_rate: float
    top_false_positives: List[Dict[str, Any]]
    top_false_negatives: List[Dict[str, Any]]
    blind_spots: List[SliceError]
    slice_analysis: List[SliceError]
    mean_correct_confidence: float
    mean_error_confidence: float


class ModelErrorAnalyzer:
    """
    Diagnoses model failure modes on the locked test partition.
    """
    def __init__(self, top_n_errors: int = 5):
        self.top_n_errors = top_n_errors

    def analyze(
        self,
        model: Any,
        test_df: pd.DataFrame,
        target_column: str,
        feature_columns: Optional[List[str]] = None,
        preprocessor: Optional[Any] = None,
    ) -> ErrorProfile:
        df_clean = test_df.dropna(subset=[target_column]).reset_index(drop=True)
        if df_clean.empty:
            raise ValueError("No valid non-null target rows available for error analysis.")

        X_test_raw = df_clean.drop(columns=[target_column])
        y_test = df_clean[target_column].values

        # Encode features using fitted training preprocessor when provided to prevent train/test skew
        if preprocessor is not None:
            X_encoded = preprocessor.transform(X_test_raw)
        elif feature_columns:
            # Backward-compatible encoding for external models fit via pd.get_dummies
            X_encoded = pd.get_dummies(X_test_raw, drop_first=True, dtype=float).fillna(0.0)
        else:
            prep = Preprocessor(max_categories=25, impute_strategy="median")
            X_encoded = prep.fit_transform(X_test_raw)

        # Align columns if feature_columns is provided
        if feature_columns:
            X_encoded = X_encoded.reindex(columns=feature_columns, fill_value=0.0).fillna(0.0)

        X_test = X_encoded.values

        # Predictions
        preds = model.predict(X_test)
        has_proba = hasattr(model, "predict_proba")
        prob_matrix = model.predict_proba(X_test) if has_proba else None

        total_samples = len(y_test)
        unique_labels = np.unique(np.concatenate([y_test, preds]))
        is_binary = len(unique_labels) <= 2

        if is_binary and set(unique_labels).issubset({0, 1}):
            probs = prob_matrix[:, 1] if (prob_matrix is not None and prob_matrix.shape[1] > 1) else preds.astype(float)
            cm = confusion_matrix(y_test, preds, labels=[0, 1])
            tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
            total_errors = fp + fn
            overall_error_rate = float(total_errors / max(1, total_samples))
            fpr = float(fp / max(1, fp + tn))
            fnr = float(fn / max(1, fn + tp))

            correct_mask = (preds == y_test)
            error_mask = ~correct_mask
            confidences = np.where(preds == 1, probs, 1.0 - probs)
            mean_correct_conf = float(np.mean(confidences[correct_mask])) if np.any(correct_mask) else 0.0
            mean_error_conf = float(np.mean(confidences[error_mask])) if np.any(error_mask) else 0.0

            fp_indices = np.where((preds == 1) & (y_test == 0))[0]
            fp_sorted = fp_indices[np.argsort(-probs[fp_indices])][:self.top_n_errors]
            top_fps = []
            for idx in fp_sorted:
                row_dict = df_clean.iloc[idx].to_dict()
                row_dict["_predicted_prob"] = round(float(probs[idx]), 4)
                row_dict["_error_type"] = "False Positive"
                top_fps.append(row_dict)

            fn_indices = np.where((preds == 0) & (y_test == 1))[0]
            fn_sorted = fn_indices[np.argsort(probs[fn_indices])][:self.top_n_errors]
            top_fns = []
            for idx in fn_sorted:
                row_dict = df_clean.iloc[idx].to_dict()
                row_dict["_predicted_prob"] = round(float(probs[idx]), 4)
                row_dict["_error_type"] = "False Negative"
                top_fns.append(row_dict)
        else:
            # Multiclass support: compute overall error statistics and top high-confidence mistakes
            correct_mask = (preds == y_test)
            error_mask = ~correct_mask
            total_errors = int(np.sum(error_mask))
            overall_error_rate = float(total_errors / max(1, total_samples))
            tp = int(np.sum(correct_mask))
            tn = 0
            fp = total_errors
            fn = 0
            fpr = overall_error_rate
            fnr = overall_error_rate

            if prob_matrix is not None:
                confidences = np.max(prob_matrix, axis=1)
            else:
                confidences = np.ones(total_samples, dtype=float)
            mean_correct_conf = float(np.mean(confidences[correct_mask])) if np.any(correct_mask) else 0.0
            mean_error_conf = float(np.mean(confidences[error_mask])) if np.any(error_mask) else 0.0

            err_indices = np.where(error_mask)[0]
            err_sorted = err_indices[np.argsort(-confidences[err_indices])][:self.top_n_errors]
            top_fps = []
            for idx in err_sorted:
                row_dict = df_clean.iloc[idx].to_dict()
                row_dict["_predicted_prob"] = round(float(confidences[idx]), 4)
                row_dict["_error_type"] = f"Predicted {preds[idx]} (Actual {y_test[idx]})"
                top_fps.append(row_dict)
            top_fns = []

        # Slicing Analysis: check categorical features for subgroup blind spots
        slice_results: List[SliceError] = []
        blind_spots: List[SliceError] = []

        cat_cols = [
            c for c in df_clean.columns
            if c != target_column and (
                pd.api.types.is_string_dtype(df_clean[c].dtype)
                or isinstance(df_clean[c].dtype, pd.CategoricalDtype)
                or df_clean[c].dtype == object
                or isinstance(df_clean[c].dtype, pd.StringDtype)
                or (not pd.api.types.is_float_dtype(df_clean[c].dtype) and df_clean[c].nunique() <= 15)
            )
            and df_clean[c].nunique() <= 30
        ]

        for col in cat_cols:
            for val, grp in df_clean.groupby(col, observed=False):
                pos_in_test = grp.index.to_numpy()
                grp_errors = int(np.sum(error_mask[pos_in_test]))
                grp_total = len(grp)
                if grp_total >= 5:  # Minimum sample size for slice assessment
                    grp_err_rate = float(grp_errors / grp_total)
                    is_blind = bool(grp_err_rate > 1.5 * overall_error_rate and grp_errors > 0)
                    se = SliceError(
                        feature=col,
                        slice_value=str(val),
                        sample_count=grp_total,
                        error_count=grp_errors,
                        error_rate=round(grp_err_rate, 4),
                        is_blind_spot=is_blind,
                    )
                    slice_results.append(se)
                    if is_blind:
                        blind_spots.append(se)

        return ErrorProfile(
            total_samples=total_samples,
            total_errors=total_errors,
            overall_error_rate=round(overall_error_rate, 4),
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            false_positive_rate=round(fpr, 4),
            false_negative_rate=round(fnr, 4),
            top_false_positives=top_fps,
            top_false_negatives=top_fns,
            blind_spots=blind_spots,
            slice_analysis=slice_results,
            mean_correct_confidence=round(mean_correct_conf, 4),
            mean_error_confidence=round(mean_error_conf, 4),
        )
