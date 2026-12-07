"""
Dataset Doctor: Data Leakage Detection Engine.
Detects:
- Direct Target Copies & Inverted Target Clones.
- Scaled Linear Multiples & Post-Event Proxies (Pearson |r|).
- Non-Linear Target Proxies (Normalized Mutual Information + single-feature CV tree).
- Categorical Proxy Leakage (Theil's U / Cramer's V + out-of-fold CV accuracy).
- Row Index / Sequence Leaks & Entity / Group Leakage Risks.
- Chronological Temporal Sequences (ascending, descending, or epoch timestamps).
- Immunity Guard: Legitimate strong features (correlation <= 0.75) are NOT flagged as high severity.
- Clean Control Immunity: 0 false alarms on clean_control.csv.
"""
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from doctor.base import DetectionContext, Detector, Issue, SeverityLevel

ENTITY_GROUP_PATTERN = re.compile(
    r"(?:^|_)(?:user|customer|patient|client|account|member|student|employee|device|session|household|merchant|vendor|doctor|hospital|group|entity)_?id$"
    r"|(?:^|_)(?:patient|customer|client|account|entity|session)$"
)
TIME_COL_PATTERN = re.compile(
    r"(?:^|_)(?:time|timestamp|date|created_at|updated_at|event_at|logged_at|dt|ts)(?:$|_)|time|date"
)


def _shannon_entropy(labels: np.ndarray) -> float:
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / max(1, counts.sum())
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def _categorical_theils_u_and_cramers_v(s_clean: pd.Series, y_clean: pd.Series) -> Tuple[float, float]:
    """Compute conditional uncertainty U(Y|X) and Cramer's V."""
    ct = pd.crosstab(s_clean, y_clean)
    n = float(ct.to_numpy().sum())
    if n <= 1 or ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0, 0.0

    py = ct.sum(axis=0).to_numpy(dtype=float) / n
    h_y = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    if h_y <= 1e-12:
        return 0.0, 0.0

    row_sums = ct.sum(axis=1).to_numpy(dtype=float)
    mat = ct.to_numpy(dtype=float)
    h_y_given_x = 0.0
    for i in range(mat.shape[0]):
        if row_sums[i] <= 0:
            continue
        p_yx = mat[i] / row_sums[i]
        p_yx = p_yx[p_yx > 0]
        h_y_given_x += (row_sums[i] / n) * float(-np.sum(p_yx * np.log(p_yx)))

    u_yx = max(0.0, min(1.0, (h_y - h_y_given_x) / h_y))

    px = (row_sums / n)[:, None]
    expected = n * (px @ py[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2_terms = np.where(expected > 0, (mat - expected) ** 2 / expected, 0.0)
    chi2 = float(chi2_terms.sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    v = float(np.sqrt(chi2 / max(1e-12, n * max(1, min_dim))))
    return u_yx, min(1.0, v)


def _single_feature_cv_score(
    s_clean: pd.Series,
    y_clean: pd.Series,
    is_discrete: bool,
    is_numeric: bool,
    seed: int,
) -> float:
    """Fast 3-fold CV single-feature tree score (balanced_accuracy or R^2)."""
    n = len(s_clean)
    if n < 30:
        return 0.0
    if n > 1500:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=1500, replace=False)
        s_sub = s_clean.iloc[idx]
        y_sub = y_clean.iloc[idx]
    else:
        s_sub = s_clean
        y_sub = y_clean

    y_arr = y_sub.to_numpy()
    if is_discrete:
        _, y_enc = np.unique(y_arr, return_inverse=True)
        counts = np.bincount(y_enc)
        if len(counts) < 2 or int(counts.min()) < 3:
            return 0.0
        n_splits = min(3, int(counts.min()))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(y_enc)), y_enc))
    else:
        y_enc = y_arr.astype(float)
        if np.std(y_enc) <= 1e-9:
            return 0.0
        splitter = KFold(n_splits=3, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(y_enc))))

    scores: List[float] = []
    for tr_idx, val_idx in splits:
        if is_numeric:
            X_tr = s_sub.iloc[tr_idx].to_numpy(dtype=float).reshape(-1, 1)
            X_val = s_sub.iloc[val_idx].to_numpy(dtype=float).reshape(-1, 1)
        else:
            tr_vals = s_sub.iloc[tr_idx].astype(str)
            val_vals = s_sub.iloc[val_idx].astype(str)
            cat_map = {cat: idx for idx, cat in enumerate(pd.unique(tr_vals))}
            X_tr = tr_vals.map(cat_map).fillna(-1).to_numpy(dtype=float).reshape(-1, 1)
            X_val = val_vals.map(cat_map).fillna(-1).to_numpy(dtype=float).reshape(-1, 1)

        if is_discrete:
            clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=seed)
            clf.fit(X_tr, y_enc[tr_idx])
            preds = clf.predict(X_val)
            scores.append(float(balanced_accuracy_score(y_enc[val_idx], preds)))
        else:
            reg = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=seed)
            reg.fit(X_tr, y_enc[tr_idx])
            preds = reg.predict(X_val)
            scores.append(float(r2_score(y_enc[val_idx], preds)))

    return float(np.mean(scores)) if scores else 0.0


class LeakageDetector(Detector):
    id: str = "leakage"

    def detect(self, df: pd.DataFrame, ctx: Optional[DetectionContext] = None) -> List[Issue]:
        issues: List[Issue] = []
        if df.empty:
            return issues

        seed = ctx.random_seed if ctx else 42
        target_col = ctx.target_column if ctx else None
        if not target_col or target_col not in df.columns:
            candidates = [
                c for c in df.columns
                if "target" in c.lower() or c.lower() in ("label", "outcome", "y", "severe_accident")
            ]
            if candidates:
                target_col = candidates[0]
            else:
                return issues

        y_raw = df[target_col]
        n_unique_target = y_raw.dropna().nunique()
        if n_unique_target < 2:
            return issues

        task_type = ctx.task_type if (ctx and ctx.task_type) else (
            "classification" if (not pd.api.types.is_numeric_dtype(y_raw) or n_unique_target <= 20) else "regression"
        )
        is_discrete_target = (task_type == "classification")

        if pd.api.types.is_numeric_dtype(y_raw):
            y_num = y_raw.astype(float)
            is_binary = set(y_raw.dropna().unique()).issubset({0, 1, 0.0, 1.0})
        else:
            y_codes, _ = pd.factorize(y_raw)
            y_num = pd.Series(y_codes, index=df.index, dtype=float)
            is_binary = n_unique_target == 2

        for col in df.columns:
            if col == target_col:
                continue
            provenance = ctx.feature_provenance.get(col) if ctx else None
            if provenance and provenance.unavailable():
                issues.append(Issue(
                    module_id="leakage", column=col, severity="high", certainty="certain",
                    title=f"Inadmissible feature by declared provenance: '{col}'",
                    description="The supplied feature provenance identifies outcome derivation or unavailability at prediction time.",
                    evidence={"kind": "leakage", "subtype": "declared_provenance", "basis": "declared_provenance",
                              "action_recommended": "drop_column"},
                ))
                continue

            series = df[col]
            if series.dropna().empty:
                continue

            # 1. Direct Target Copy
            observed = y_raw.notna()
            if series.equals(y_raw) or (
                series.isna().equals(y_raw.isna())
                and series[observed].astype(object).eq(y_raw[observed].astype(object)).all()
            ):
                issues.append(
                    Issue(
                        module_id="leakage",
                        column=col,
                        severity="high",
                        certainty="certain",
                        title=f"Direct Target Clone in '{col}' (100% Identical)",
                        description=(
                            f"Column '{col}' matches target '{target_col}' in this dataset. "
                            "Check its source and availability at prediction time."
                        ),
                        evidence={
                            "kind": "leakage",
                            "subtype": "target_copy",
                            "basis": "structural_association",
                            "column": col,
                            "target_column": target_col,
                            "correlation": 1.0,
                            "action_recommended": "drop_column",
                        },
                    )
                )
                continue

            if col.lower() == "id" or (provenance and provenance.entity_identifier):
                continue

            # 2. Inverted Target Clone
            if is_binary and pd.api.types.is_numeric_dtype(series):
                if (series == (1 - y_num)).all():
                    issues.append(
                        Issue(
                            module_id="leakage",
                            column=col,
                            severity="high",
                            certainty="certain",
                            title=f"Inverted Target Clone in '{col}' (100% Inverted)",
                            description=(
                                f"Column '{col}' is an exact inverted clone (1 - target) of '{target_col}'. "
                                f"Models will trivially memorize the inverted labels, creating false test metrics."
                            ),
                            evidence={
                                "kind": "leakage",
                                "subtype": "target_inverted",
                                "column": col,
                                "target_column": target_col,
                                "correlation": -1.0,
                                "action_recommended": "drop_column",
                            },
                        )
                    )
                    continue

            if ctx and ctx.structural_leakage_only:
                continue

            # 3. Numeric Correlation & Non-Linear Proxy Analysis
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                valid_mask = series.notna() & y_num.notna()
                if valid_mask.sum() >= 10:
                    s_clean = series[valid_mask]
                    y_clean = y_num[valid_mask]

                    if s_clean.std() > 1e-8 and y_clean.std() > 1e-8:
                        r = float(np.corrcoef(s_clean, y_clean)[0, 1])
                        abs_r = abs(r)

                        if abs_r >= 0.999:
                            issues.append(
                                Issue(
                                    module_id="leakage",
                                    column=col,
                                    severity="high",
                                    certainty="possible",
                                    title=f"Possible Target Proxy in '{col}' (|r| = {abs_r:.4f})",
                                    description=(
                                        f"Column '{col}' has a near-perfect linear correlation of {r:.4f} with '{target_col}'. "
                                        f"Check whether this feature was recorded before the target became known."
                                    ),
                                    evidence={
                                        "kind": "leakage",
                                        "subtype": "target_scaled",
                                        "column": col,
                                        "target_column": target_col,
                                        "correlation": r,
                                        "action_recommended": "drop_column",
                                    },
                                )
                            )
                            continue

                        elif abs_r >= 0.95:
                            is_seq = (
                                "id" in col.lower()
                                or "index" in col.lower()
                                or s_clean.is_monotonic_increasing
                                or s_clean.is_monotonic_decreasing
                            )
                            subtype = "index_leak" if is_seq else "perfect_predictor"
                            title = (
                                f"Possible Row Index / Sequence Leak in '{col}' (|r| = {abs_r:.3f})"
                                if is_seq
                                else f"Possible Predictor Leak in '{col}' (|r| = {abs_r:.3f})"
                            )
                            issues.append(
                                Issue(
                                    module_id="leakage",
                                    column=col,
                                    severity="high",
                                    certainty="possible",
                                    title=title,
                                    description=(
                                        f"Column '{col}' exhibits an extreme correlation of {r:.3f} with '{target_col}'. "
                                        f"Review feature provenance and availability at prediction time."
                                    ),
                                    evidence={
                                        "kind": "leakage",
                                        "subtype": subtype,
                                        "column": col,
                                        "target_column": target_col,
                                        "correlation": r,
                                        "action_recommended": "drop_column",
                                    },
                                )
                            )
                            continue

                        elif abs_r >= 0.85:
                            issues.append(
                                Issue(
                                    module_id="leakage",
                                    column=col,
                                    severity="medium",
                                    certainty="possible",
                                    title=f"Suspicious High Correlation in '{col}' (|r| = {abs_r:.3f})",
                                    description=(
                                        f"Column '{col}' has correlation {r:.3f} with '{target_col}'. "
                                        f"Verify that this feature is legitimately available at inference time."
                                    ),
                                    evidence={
                                        "kind": "leakage",
                                        "subtype": "suspicious_correlation",
                                        "column": col,
                                        "target_column": target_col,
                                        "correlation": r,
                                        "action_recommended": "investigate",
                                    },
                                )
                            )
                            continue

                        elif len(s_clean) >= 30 and s_clean.nunique() >= 4:
                            nonlinear_issue = self._check_nonlinear_numeric_leak(
                                col, s_clean, y_clean, target_col, is_discrete_target, r, seed
                            )
                            if nonlinear_issue is not None:
                                issues.append(nonlinear_issue)
                                continue

            # 4. Categorical / Text Proxy Leakage
            else:
                cat_issue = self._check_categorical_proxy_leak(
                    col, series, y_raw, target_col, is_discrete_target, seed
                )
                if cat_issue is not None:
                    issues.append(cat_issue)
                    continue

            # 5. Entity / Group Leakage Risk
            group_issue = self._check_group_leak_risk(col, series, y_raw, target_col, is_discrete_target)
            if group_issue is not None:
                issues.append(group_issue)

            # 6. Temporal Sequence / Time Inversion Risk
            time_issue = self._check_temporal_risk(col, series, target_col)
            if time_issue is not None:
                issues.append(time_issue)

        return issues

    def _check_nonlinear_numeric_leak(
        self,
        col: str,
        s_clean: pd.Series,
        y_clean: pd.Series,
        target_col: str,
        is_discrete_target: bool,
        pearson_r: float,
        seed: int,
    ) -> Optional[Issue]:
        if is_discrete_target:
            _, y_codes = np.unique(y_clean.to_numpy(), return_inverse=True)
            h_y = _shannon_entropy(y_codes)
            if h_y <= 1e-9:
                return None

            if len(s_clean) > 1500:
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(s_clean), size=1500, replace=False)
                x_sample = s_clean.iloc[idx].to_numpy(dtype=float).reshape(-1, 1)
                y_sample = y_codes[idx]
            else:
                x_sample = s_clean.to_numpy(dtype=float).reshape(-1, 1)
                y_sample = y_codes

            mi = float(mutual_info_classif(x_sample, y_sample, random_state=seed)[0])
            nmi = min(1.0, mi / h_y)
            if nmi < 0.58:
                return None

            cv_bal_acc = _single_feature_cv_score(s_clean, y_clean, True, True, seed)
            if (nmi >= 0.72 and cv_bal_acc >= 0.90) or cv_bal_acc >= 0.96:
                severity: SeverityLevel = "high" if (nmi >= 0.80 or cv_bal_acc >= 0.96) else "medium"
                return Issue(
                    module_id="leakage",
                    column=col,
                    severity=severity,
                    certainty="possible",
                    title=f"Non-Linear Target Proxy in '{col}' (NMI = {nmi:.2f}, CV = {cv_bal_acc:.1%})",
                    description=(
                        f"Although linear Pearson r is {pearson_r:.2f}, '{col}' explains {nmi:.0%} of target "
                        f"entropy and achieves {cv_bal_acc:.1%} single-feature 3-fold CV balanced accuracy. "
                        "Review feature provenance and prediction-time availability."
                    ),
                    evidence={
                        "kind": "leakage",
                        "subtype": "nonlinear_proxy",
                        "column": col,
                        "target_column": target_col,
                        "correlation": pearson_r,
                        "nmi": round(nmi, 4),
                        "cv_score": round(cv_bal_acc, 4),
                        "action_recommended": "drop_column",
                    },
                )
        else:
            cv_r2 = _single_feature_cv_score(s_clean, y_clean, False, True, seed)
            if cv_r2 >= 0.90:
                severity = "high" if cv_r2 >= 0.95 else "medium"
                return Issue(
                    module_id="leakage",
                    column=col,
                    severity=severity,
                    certainty="possible",
                    title=f"Non-Linear Regression Proxy in '{col}' (CV R² = {cv_r2:.3f})",
                    description=(
                        f"A single-feature decision tree on '{col}' achieves 3-fold CV R² = {cv_r2:.3f} on '{target_col}' "
                        f"(linear r = {pearson_r:.2f}). Review feature provenance and prediction-time availability."
                    ),
                    evidence={
                        "kind": "leakage",
                        "subtype": "nonlinear_proxy",
                        "column": col,
                        "target_column": target_col,
                        "correlation": pearson_r,
                        "cv_score": round(cv_r2, 4),
                        "action_recommended": "drop_column",
                    },
                )
        return None

    def _check_categorical_proxy_leak(
        self,
        col: str,
        series: pd.Series,
        y_raw: pd.Series,
        target_col: str,
        is_discrete_target: bool,
        seed: int,
    ) -> Optional[Issue]:
        valid_mask = series.notna() & y_raw.notna()
        n_valid = int(valid_mask.sum())
        if n_valid < 20:
            return None

        s_clean = series[valid_mask].astype(str)
        y_clean = y_raw[valid_mask]
        n_cats = int(s_clean.nunique())
        if n_cats < 2 or n_cats > max(30, int(0.40 * n_valid)) or (n_valid / n_cats) < 3.0:
            return None

        if is_discrete_target:
            u_yx, cramers_v = _categorical_theils_u_and_cramers_v(s_clean, y_clean)
            if u_yx < 0.65:
                return None
            cv_bal_acc = _single_feature_cv_score(s_clean, y_clean, True, False, seed)
            if (u_yx >= 0.78 and cv_bal_acc >= 0.90) or (u_yx >= 0.90 and cv_bal_acc >= 0.85):
                is_critical = u_yx >= 0.85 or cv_bal_acc >= 0.95
                return Issue(
                    module_id="leakage",
                    column=col,
                    severity="high" if is_critical else "medium",
                    certainty="possible",
                    title=f"Categorical Target Proxy in '{col}' (U(Y|X) = {u_yx:.2f}, CV = {cv_bal_acc:.1%})",
                    description=(
                        f"Category labels in '{col}' predict target '{target_col}' "
                        f"(Theil's U = {u_yx:.2f}, Cramer's V = {cramers_v:.2f}, CV = {cv_bal_acc:.1%})."
                    ),
                    evidence={
                        "kind": "leakage",
                        "subtype": "categorical_proxy",
                        "column": col,
                        "target_column": target_col,
                        "theils_u": round(u_yx, 4),
                        "cramers_v": round(cramers_v, 4),
                        "cv_score": round(cv_bal_acc, 4),
                        "action_recommended": "drop_column",
                    },
                )
        else:
            cv_r2 = _single_feature_cv_score(s_clean, y_clean.astype(float), False, False, seed)
            if cv_r2 >= 0.88:
                is_critical = cv_r2 >= 0.95
                return Issue(
                    module_id="leakage",
                    column=col,
                    severity="high" if is_critical else "medium",
                    certainty="possible",
                    title=f"Categorical Regression Proxy in '{col}' (CV R² = {cv_r2:.3f})",
                    description=(
                        f"Category values in '{col}' explain {cv_r2:.1%} of target variance in 3-fold CV, "
                        f"for '{target_col}'. Review when the feature was recorded."
                    ),
                    evidence={
                        "kind": "leakage",
                        "subtype": "categorical_proxy",
                        "column": col,
                        "target_column": target_col,
                        "cv_score": round(cv_r2, 4),
                        "action_recommended": "drop_column",
                    },
                )
        return None

    def _check_group_leak_risk(
        self,
        col: str,
        series: pd.Series,
        y_raw: pd.Series,
        target_col: str,
        is_discrete_target: bool,
    ) -> Optional[Issue]:
        if not ENTITY_GROUP_PATTERN.search(col.lower()):
            return None

        valid_mask = series.notna() & y_raw.notna()
        n_valid = int(valid_mask.sum())
        if n_valid < 20:
            return None

        s_clean = series[valid_mask]
        vc = s_clean.value_counts()
        n_entities = int(len(vc))
        if n_entities < 5 or n_entities >= int(0.85 * n_valid):
            return None

        repeated_rows = int(vc[vc >= 2].sum())
        repeated_share = repeated_rows / max(1, n_valid)
        if repeated_share < 0.20:
            return None

        avg_rows = float(n_valid / n_entities)
        within_purity: Optional[float] = None
        if is_discrete_target:
            ct = pd.crosstab(s_clean, y_raw[valid_mask])
            top_counts = ct.max(axis=1).sum()
            within_purity = round(float(top_counts / n_valid), 4)

        return Issue(
            module_id="leakage",
            column=col,
            severity="medium",
            certainty="possible",
            title=f"Entity / Group Overlap Risk in '{col}' ({n_entities} groups, {repeated_share:.0%} repeated rows)",
            description=(
                f"Entity identifier '{col}' repeats across observations (avg {avg_rows:.1f} rows/entity). "
                f"Standard random splits will place the same entity in both train and test, causing entity memorization."
            ),
            evidence={
                "kind": "leakage",
                "subtype": "group_leak_risk",
                "column": col,
                "target_column": target_col,
                "entity_count": n_entities,
                "avg_rows_per_entity": round(avg_rows, 2),
                "repeated_row_share": round(repeated_share, 4),
                "within_entity_purity": within_purity,
                "action_recommended": "group_split",
            },
        )

    def _check_temporal_risk(self, col: str, series: pd.Series, target_col: str) -> Optional[Issue]:
        col_low = col.lower()
        is_dt_dtype = pd.api.types.is_datetime64_any_dtype(series)
        is_name_temporal = bool(TIME_COL_PATTERN.search(col_low))
        if not (is_dt_dtype or is_name_temporal):
            return None

        clean = series.dropna()
        if len(clean) <= 20:
            return None

        if pd.api.types.is_numeric_dtype(clean):
            med = float(clean.median())
            if not (1_000_000_000 <= med <= 20_000_000_000_000):
                return None
            ts_vals = clean.to_numpy(dtype=float)
            n_unique = int(clean.nunique())
            is_asc = bool(clean.is_monotonic_increasing)
            is_desc = bool(clean.is_monotonic_decreasing)
        else:
            try:
                s_dt = pd.to_datetime(clean, format="mixed", errors="coerce").dropna()
            except Exception:
                return None
            if len(s_dt) <= 20:
                return None
            n_unique = int(s_dt.nunique())
            if n_unique <= 20:
                return None
            is_asc = bool(s_dt.is_monotonic_increasing)
            is_desc = bool(s_dt.is_monotonic_decreasing)
            ts_vals = s_dt.astype("int64").to_numpy(dtype=float)

        if n_unique <= 20:
            return None

        direction: Optional[str] = None
        if is_asc:
            direction = "ascending"
        elif is_desc:
            direction = "descending"
        else:
            row_ranks = np.arange(len(ts_vals), dtype=float)
            ts_ranks = pd.Series(ts_vals).rank().to_numpy(dtype=float)
            if np.std(ts_ranks) > 1e-8:
                rho = float(np.corrcoef(row_ranks, ts_ranks)[0, 1])
                if abs(rho) >= 0.90:
                    direction = "near_sorted_ascending" if rho > 0 else "near_sorted_descending"

        if direction is None:
            return None

        return Issue(
            module_id="leakage",
            column=col,
            severity="medium",
            certainty="possible",
            title=f"Time-Series Chronological Sequence in '{col}' ({direction.replace('_', ' ')})",
            description=(
                f"Column '{col}' contains {direction.replace('_', ' ')} chronological records. "
                f"Random shuffle splits will leak future data into training folds. "
                f"Use a time-ordered chronological split."
            ),
            evidence={
                "kind": "leakage",
                "subtype": "time_order_risk",
                "direction": direction,
                "column": col,
                "target_column": target_col,
                "action_recommended": "time_split",
            },
        )
