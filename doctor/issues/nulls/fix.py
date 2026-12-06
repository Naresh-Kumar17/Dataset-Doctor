"""
Dataset Doctor: Missing Values Transformer & Fixer.
Rules:
- fit() learns parameters strictly from training data only.
- transform() applies learned parameters to train or test.
- Row-dropping is strictly restricted to train sets; test rows are NEVER dropped.
- On test data when drop_rows was selected for train, missing test values are filled
  with the train-fitted fallback to preserve test set row counts and schema integrity.
- Test values change ONLY in cells that were null (or confirmed tokens/sentinels).
- Multivariate strategies (knn, iterative) fit predictors strictly on train and exclude the target column.
"""
import re as _re
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from doctor.base import Decision, Fixer

_ID_NAME_RE = _re.compile(r"^(?:id|uuid|guid)$|.*(?:_|-)(?:id|uuid|guid)$")
_CASE_INSENSITIVE_NULL_TOKENS = {"", "?", "-", "n/a", "n.a.", "null", "none", "nan"}


def _normalize_series_tokens(series: pd.Series, extra_tokens: List[Any]) -> pd.Series:
    """Replace explicit tokens, sentinels (string and numeric forms), and standard missing strings with NaN."""
    s = series.copy()
    expanded_raw: List[Any] = []
    lower_str_tokens: set = set(_CASE_INSENSITIVE_NULL_TOKENS)

    for tok in extra_tokens or []:
        if tok is None or (isinstance(tok, float) and np.isnan(tok)):
            continue
        expanded_raw.append(tok)
        tok_s = str(tok).strip()
        if tok_s:
            expanded_raw.append(tok_s)
            lower_str_tokens.add(tok_s.lower())
        try:
            f_val = float(tok)
            if np.isfinite(f_val):
                expanded_raw.append(f_val)
                if f_val.is_integer():
                    expanded_raw.append(int(f_val))
                    expanded_raw.append(str(int(f_val)))
        except (ValueError, TypeError):
            pass

    if expanded_raw:
        s = s.replace(list(dict.fromkeys(expanded_raw)), np.nan)

    is_object_or_str = s.dtype == object or isinstance(s.dtype, pd.StringDtype)
    if is_object_or_str:
        non_null = s.notna()
        if non_null.any():
            stripped = s.loc[non_null].astype(str).str.strip()
            null_match = stripped.str.lower().isin(lower_str_tokens)
            if null_match.any():
                s.loc[stripped.index[null_match]] = np.nan
    return s


def _select_numeric_predictors(
    df: pd.DataFrame,
    target_col_excluded: Optional[str],
    exclude_extra: Optional[set] = None,
    max_cols: int = 15,
) -> List[str]:
    exclude = set(exclude_extra or set())
    if target_col_excluded:
        exclude.add(target_col_excluded)

    cols: List[str] = []
    for c in df.columns:
        if c in exclude or _ID_NAME_RE.match(str(c).lower()):
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = pd.to_numeric(s, errors="coerce").dropna()
            if len(clean) >= 3 and clean.nunique() >= 2:
                cols.append(c)
        if len(cols) >= max_cols:
            break
    return cols


def _knn_impute_rows(
    df_out: pd.DataFrame,
    col: str,
    null_mask: pd.Series,
    fitted: Dict[str, Any],
) -> pd.Series:
    feat_cols: List[str] = fitted.get("feature_cols", [])
    donor_X = fitted.get("donor_X")
    donor_y = fitted.get("donor_y")
    fallback = fitted.get("fallback_median", 0.0)
    pred_medians = fitted.get("pred_medians", {})
    pred_scales = fitted.get("pred_scales", {})
    k = int(fitted.get("n_neighbors", 5))

    result = pd.to_numeric(df_out[col], errors="coerce").astype(float)
    if not null_mask.any():
        return result

    available = [c for c in feat_cols if c in df_out.columns]
    if not available or not donor_X or not donor_y:
        return result.fillna(fallback)

    col_indices = [feat_cols.index(c) for c in available]
    D_X = np.asarray(donor_X, dtype=float)[:, col_indices]
    D_y = np.asarray(donor_y, dtype=float)
    D_obs = ~np.isnan(D_X)
    D_clean = np.where(D_obs, D_X, 0.0)

    q_df = pd.DataFrame(index=df_out.index[null_mask])
    for c in available:
        med = float(pred_medians.get(c, 0.0))
        scale = float(pred_scales.get(c, 1.0)) or 1.0
        vals = pd.to_numeric(df_out.loc[null_mask, c], errors="coerce").to_numpy(dtype=float)
        q_df[c] = np.where(np.isnan(vals), np.nan, (vals - med) / scale)

    Q = q_df[available].to_numpy(dtype=float)
    preds = np.empty(len(Q), dtype=float)
    k_eff = max(1, min(k, len(D_y)))

    for i in range(len(Q)):
        q_row = Q[i]
        q_obs = ~np.isnan(q_row)
        if not q_obs.any():
            preds[i] = float(fallback)
            continue
        common = D_obs & q_obs[None, :]
        valid_counts = common.sum(axis=1)
        valid_donors = valid_counts > 0
        if not valid_donors.any():
            preds[i] = float(fallback)
            continue
        diff = np.where(common[valid_donors], D_clean[valid_donors] - np.where(q_obs, q_row, 0.0)[None, :], 0.0)
        sq_dist = (diff ** 2).sum(axis=1) / valid_counts[valid_donors]
        dists = np.sqrt(sq_dist)
        top_idx = np.argsort(dists)[:k_eff]
        top_d = dists[top_idx]
        top_y = D_y[valid_donors][top_idx]
        if np.any(top_d <= 1e-12):
            preds[i] = float(np.mean(top_y[top_d <= 1e-12]))
        else:
            weights = 1.0 / top_d
            preds[i] = float(np.sum(weights * top_y) / np.sum(weights))

    result.loc[null_mask] = preds
    return result


class NullFixer(Fixer):
    """
    Applies data transformations to remediate missing values in a leak-free manner.
    """
    id: str = "nulls_fixer"
    rows_may_be_dropped_from: str = "train"

    def fit(self, train_df: pd.DataFrame, decision: Decision) -> Dict[str, Any]:
        """
        Learns transformation parameters strictly from train_df.
        """
        col = decision.column
        option = decision.option_id
        params = decision.params or {}

        if not col or col not in train_df.columns:
            return {"option": "leave", "column": col}

        series = train_df[col].copy()
        # Collect explicit hidden tokens / sentinels if specified in decision
        tokens_to_null = list(params.get("tokens_to_null", []))
        series = _normalize_series_tokens(series, tokens_to_null)

        valid_vals = series.dropna()
        is_numeric = pd.api.types.is_numeric_dtype(series)
        if not is_numeric and not valid_vals.empty:
            has_leading_zero_code = valid_vals.astype(str).str.strip().str.match(r"^0\d+$").any()
            if not has_leading_zero_code:
                parsed_num = pd.to_numeric(valid_vals, errors="coerce")
                if parsed_num.notna().all():
                    valid_vals = parsed_num
                    is_numeric = True

        # 1. Calculate train-only baseline statistics
        if is_numeric and not valid_vals.empty:
            train_median = float(valid_vals.median())
            train_mean = float(valid_vals.mean())
            mode_s = valid_vals.mode()
            train_mode = float(mode_s.iloc[0]) if not mode_s.empty else train_median
        else:
            train_median = None
            train_mean = None
            mode_s = valid_vals.mode() if not valid_vals.empty else pd.Series(["UNKNOWN"])
            train_mode = mode_s.iloc[0] if not mode_s.empty else "UNKNOWN"

        fitted: Dict[str, Any] = {
            "option": option,
            "column": col,
            "is_numeric": is_numeric,
            "tokens_to_null": tokens_to_null,
            "train_median": train_median,
            "train_mean": train_mean,
            "train_mode": train_mode,
        }

        # 2. Option-specific parameter determination
        if option == "drop_rows":
            # Test fallback ensures test rows are never dropped
            fallback = train_median if is_numeric else train_mode
            fitted["test_fallback"] = fallback

        elif option == "drop_column":
            pass  # Drops column entirely

        elif option == "mean":
            fitted["fill_value"] = train_mean if train_mean is not None else 0.0

        elif option == "median":
            fitted["fill_value"] = train_median if train_median is not None else 0.0

        elif option == "mode":
            fitted["fill_value"] = train_mode

        elif option == "constant":
            user_val = params.get("value")
            if user_val is None:
                user_val = 0 if is_numeric else "Unknown"
            elif is_numeric:
                try:
                    user_val = float(user_val)
                except (ValueError, TypeError):
                    user_val = 0.0
            fitted["fill_value"] = user_val

        elif option == "missing_label":
            fitted["fill_value"] = "MISSING"

        elif option == "add_indicator":
            indicator_col = f"{col}_was_missing"
            sub_fill = params.get("sub_fill", "median" if is_numeric else "mode")
            if sub_fill == "mean" and train_mean is not None:
                fill_val = train_mean
            elif sub_fill == "mode":
                fill_val = train_mode
            else:
                fill_val = train_median if train_median is not None else train_mode

            fitted["indicator_col"] = indicator_col
            fitted["fill_value"] = fill_val

        elif option == "ffill_interpolate":
            fallback = train_median if is_numeric else train_mode
            fitted["fallback"] = fallback

        elif option == "knn":
            target_col = params.get("target_column")
            feat_cols = _select_numeric_predictors(train_df, col, exclude_extra={target_col} if target_col else None)
            obs_mask = pd.to_numeric(series, errors="coerce").notna() if is_numeric else pd.Series(False, index=train_df.index)
            fallback = float(train_median if train_median is not None else 0.0)
            if not is_numeric or not feat_cols or int(obs_mask.sum()) < 3:
                fitted["fallback_median"] = fallback
                fitted["feature_cols"] = []
                fitted["donor_X"] = []
                fitted["donor_y"] = []
            else:
                train_sub = train_df.loc[obs_mask]
                if len(train_sub) > 300:
                    idx = np.linspace(0, len(train_sub) - 1, num=300, dtype=int)
                    train_sub = train_sub.iloc[idx]
                pred_medians: Dict[str, float] = {}
                pred_scales: Dict[str, float] = {}
                scaled_cols: List[np.ndarray] = []
                for c in feat_cols:
                    vals_c = pd.to_numeric(train_df[c], errors="coerce")
                    clean_c = vals_c.dropna()
                    med_c = float(clean_c.median()) if not clean_c.empty else 0.0
                    std_c = float(clean_c.std()) if not clean_c.empty else 1.0
                    scale_c = std_c if std_c > 1e-9 else 1.0
                    pred_medians[c] = med_c
                    pred_scales[c] = scale_c
                    sub_vals = pd.to_numeric(train_sub[c], errors="coerce").to_numpy(dtype=float)
                    scaled_cols.append(np.where(np.isnan(sub_vals), np.nan, (sub_vals - med_c) / scale_c))
                donor_mat = np.column_stack(scaled_cols)
                donor_X_list = [
                    [None if np.isnan(v) else round(float(v), 6) for v in row]
                    for row in donor_mat
                ]
                donor_y_list = [float(v) for v in pd.to_numeric(series.loc[train_sub.index], errors="coerce").to_numpy(dtype=float)]
                fitted.update({
                    "feature_cols": feat_cols,
                    "pred_medians": pred_medians,
                    "pred_scales": pred_scales,
                    "donor_X": donor_X_list,
                    "donor_y": donor_y_list,
                    "n_neighbors": int(params.get("n_neighbors", min(5, max(1, len(donor_y_list))))),
                    "fallback_median": fallback,
                })

        elif option == "iterative":
            target_col = params.get("target_column")
            feat_cols = _select_numeric_predictors(train_df, col, exclude_extra={target_col} if target_col else None)
            obs_mask = pd.to_numeric(series, errors="coerce").notna() if is_numeric else pd.Series(False, index=train_df.index)
            fallback = float(train_median if train_median is not None else 0.0)
            if not is_numeric or not feat_cols or int(obs_mask.sum()) < 3:
                fitted.update({
                    "feature_cols": [],
                    "pred_medians": {},
                    "pred_scales": {},
                    "coef": [],
                    "intercept": fallback,
                    "fallback_median": fallback,
                })
            else:
                from sklearn.experimental import enable_iterative_imputer  # noqa: F401
                from sklearn.impute import IterativeImputer
                from sklearn.linear_model import Ridge

                pred_medians = {}
                pred_scales = {}
                X_tr_df = pd.DataFrame(index=train_df.index)
                for c in feat_cols:
                    vals_c = pd.to_numeric(train_df[c], errors="coerce")
                    clean_c = vals_c.dropna()
                    med_c = float(clean_c.median()) if not clean_c.empty else 0.0
                    std_c = float(clean_c.std()) if not clean_c.empty else 1.0
                    scale_c = std_c if std_c > 1e-9 else 1.0
                    pred_medians[c] = med_c
                    pred_scales[c] = scale_c
                    X_tr_df[c] = (vals_c - med_c) / scale_c

                y_col = pd.to_numeric(series, errors="coerce")
                joint_df = X_tr_df.copy()
                joint_df[col] = y_col
                mice = IterativeImputer(estimator=Ridge(alpha=1.0), max_iter=10, initial_strategy="median", random_state=42)
                joint_imp = mice.fit_transform(joint_df.to_numpy(dtype=float))
                X_imp = joint_imp[obs_mask.to_numpy(), : len(feat_cols)]
                y_obs = y_col.loc[obs_mask].to_numpy(dtype=float)

                reg = Ridge(alpha=1.0)
                reg.fit(X_imp, y_obs)
                fitted.update({
                    "feature_cols": feat_cols,
                    "pred_medians": pred_medians,
                    "pred_scales": pred_scales,
                    "coef": [float(w) for w in reg.coef_],
                    "intercept": float(reg.intercept_),
                    "fallback_median": fallback,
                })

        elif option == "leave":
            pass

        return fitted

    def transform(self, df: pd.DataFrame, fitted: Dict[str, Any], is_test: bool = False) -> pd.DataFrame:
        """
        Applies learned parameters to train or test set.
        """
        col = fitted.get("column")
        option = fitted.get("option", "leave")
        if not col or col not in df.columns or option == "leave":
            return df.copy()

        df_out = df.copy()

        # Step 1: Normalize any designated tokens/sentinels and standard missing strings to NaN first
        tokens_to_null = list(fitted.get("tokens_to_null", []))
        df_out[col] = _normalize_series_tokens(df_out[col], tokens_to_null)

        # Step 2: Apply chosen remediation
        if option == "drop_rows":
            if not is_test:
                # Training partition: drop rows with nulls in this column
                df_out = df_out.dropna(subset=[col])
            else:
                # Test partition: strictly preserve 100% of test rows; impute with train fallback
                df_out[col] = df_out[col].fillna(fitted.get("test_fallback"))

        elif option == "drop_column":
            if col in df_out.columns:
                df_out = df_out.drop(columns=[col])

        elif option in ("mean", "median", "mode", "constant", "missing_label"):
            fill_val = fitted.get("fill_value")
            # Preserve column dtype compatibility if possible
            if fitted.get("is_numeric") and fill_val is not None:
                try:
                    fill_val = float(fill_val)
                except (ValueError, TypeError):
                    pass
            df_out[col] = df_out[col].fillna(fill_val)

        elif option == "add_indicator":
            indicator_col = fitted.get("indicator_col", f"{col}_was_missing")
            # Add 0/1 binary indicator
            df_out[indicator_col] = df_out[col].isna().astype(int)
            # Impute the original column with learned fill_value
            fill_val = fitted.get("fill_value")
            df_out[col] = df_out[col].fillna(fill_val)

        elif option == "ffill_interpolate":
            fallback = fitted.get("fallback")
            if is_test:
                df_out[col] = df_out[col].fillna(
                    fallback if fallback is not None else (0.0 if fitted.get("is_numeric") else "MISSING")
                )
            elif fitted.get("is_numeric"):
                df_out[col] = (
                    df_out[col]
                    .interpolate(method="linear", limit_direction="both")
                    .ffill()
                    .bfill()
                    .fillna(fallback if fallback is not None else 0.0)
                )
            else:
                df_out[col] = df_out[col].ffill().bfill().fillna(fallback if fallback is not None else "MISSING")

        elif option == "knn":
            if not fitted.get("is_numeric"):
                df_out[col] = df_out[col].fillna(fitted.get("train_mode", "UNKNOWN"))
            else:
                col_num = pd.to_numeric(df_out[col], errors="coerce")
                null_mask = col_num.isna()
                if null_mask.any():
                    df_out[col] = _knn_impute_rows(df_out, col, null_mask, fitted)

        elif option == "iterative":
            if not fitted.get("is_numeric"):
                df_out[col] = df_out[col].fillna(fitted.get("train_mode", "UNKNOWN"))
            else:
                col_num = pd.to_numeric(df_out[col], errors="coerce").astype(float)
                null_mask = col_num.isna()
                feat_cols = fitted.get("feature_cols", [])
                coef = fitted.get("coef", [])
                intercept = float(fitted.get("intercept", fitted.get("fallback_median", 0.0)))
                fallback = float(fitted.get("fallback_median", 0.0))
                if null_mask.any():
                    available = [c for c in feat_cols if c in df_out.columns]
                    if len(available) == len(feat_cols) and feat_cols and len(coef) == len(feat_cols):
                        pred_medians = fitted.get("pred_medians", {})
                        pred_scales = fitted.get("pred_scales", {})
                        X_q = np.column_stack([
                            (
                                pd.to_numeric(df_out.loc[null_mask, c], errors="coerce")
                                .fillna(float(pred_medians.get(c, 0.0)))
                                .to_numpy(dtype=float)
                                - float(pred_medians.get(c, 0.0))
                            )
                            / (float(pred_scales.get(c, 1.0)) or 1.0)
                            for c in feat_cols
                        ])
                        preds = intercept + X_q @ np.asarray(coef, dtype=float)
                        col_num.loc[null_mask] = preds
                    else:
                        col_num = col_num.fillna(fallback)
                    df_out[col] = col_num

        return df_out
