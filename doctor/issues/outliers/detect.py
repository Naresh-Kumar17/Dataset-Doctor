"""
Dataset Doctor: Outliers Detection Engine (Phase 7).
Detects:
1. Domain-impossible values (e.g. negative age, age > 120, percent > 100, negative price/salary).
   - Flagged with certainty="certain", severity="high".
2. Unit mix-ups (e.g. 100x or 1000x typical median magnitude).
   - Flagged with certainty="possible", severity="medium".
3. Extreme statistical tail outliers:
   - IQR rule (1.5x / 3.0x).
   - Modified z-score (MAD - Median Absolute Deviation) for skewed continuous features.
   - 1st and 99th percentile boundaries.
4. Categorical and binary guard:
   - Strictly 0 flags on binary or categorical columns.
Implements the Detector interface from doctor/base.py.
"""
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

from doctor.base import CertaintyLevel, DetectionContext, Detector, Issue, SeverityLevel
from doctor.issues.outliers.explain import explain_outliers_issue


def compute_skewness(vals: np.ndarray) -> float:
    """Computes Fisher-Pearson sample skewness."""
    if len(vals) < 3:
        return 0.0
    mean = np.mean(vals)
    std = np.std(vals, ddof=1)
    if std < 1e-9:
        return 0.0
    n = len(vals)
    m3 = np.sum((vals - mean) ** 3) / n
    skew = m3 / (std ** 3)
    return float(skew)


def compute_mad(vals: np.ndarray) -> Tuple[float, float]:
    """Returns (median, MAD) for a 1D numpy array."""
    if len(vals) == 0:
        return 0.0, 0.0
    med = float(np.median(vals))
    abs_dev = np.abs(vals - med)
    mad = float(np.median(abs_dev))
    return med, mad


class OutlierDetector(Detector):
    """
    Diagnostic scanner identifying domain impossible values, unit errors,
    and extreme distribution tails on numeric features.
    """
    id = "outliers"

    # Known domain patterns for physical boundary checks
    IMPOSSIBLE_RULES = [
        {
            "name": "age_bounds",
            "matches": lambda col: col.lower() == "age" or col.lower().endswith("_age"),
            "is_impossible": lambda v: v < 0 or v > 120,
            "reason": "Age must be between 0 and 120 years.",
        },
        {
            "name": "percentage_bounds",
            "matches": lambda col: (
                any(t in col.lower() for t in ["pct", "percent", "discount_pct", "tax_rate", "interest_rate", "commission_rate", "error_rate", "conversion_rate", "churn_rate"])
                or col.lower() == "rate"
            ) and not col.lower().endswith("_id"),
            "is_impossible": lambda v: v < 0 or v > 100,
            "reason": "Percentages must be within [0, 100].",
        },
        {
            "name": "non_negative_measurements",
            "matches": lambda col: any(col.lower().startswith(prefix) or col.lower().endswith(prefix) or col.lower() == prefix for prefix in [
                "salary", "income", "price", "cost", "revenue", "height", "weight", "distance", "speed", "count", "quantity"
            ]),
            "is_impossible": lambda v: v < 0,
            "reason": "Physical dimension / quantity cannot be negative.",
        },
    ]

    def detect(self, df: pd.DataFrame, ctx: Optional[DetectionContext] = None) -> List[Issue]:
        issues: List[Issue] = []
        if df.empty or len(df) == 0:
            return issues

        target_col = ctx.target_column if ctx else None
        total_rows = len(df)
        univariate_flagged_rows: set = set()

        for col in df.columns:
            series = df[col]

            # 1. Guard: Check numeric type
            if not pd.api.types.is_numeric_dtype(series):
                continue

            non_null = series.dropna()
            if len(non_null) < 5:
                continue

            # 2. Guard: 0 outlier flags on binary or low-cardinality categorical columns
            n_unique = non_null.nunique()
            if n_unique <= 2:
                # Binary or constant -> strictly skip
                continue

            # If column name indicates an ID or sequential index, skip
            if col.lower() == "id" or col.lower().endswith("_id"):
                continue

            vals = non_null.to_numpy(dtype=float)
            finite_mask = np.isfinite(vals)
            vals = vals[finite_mask]
            non_null = non_null.iloc[finite_mask]
            n_vals = len(vals)
            if n_vals < 5:
                continue

            # 3. Check for Domain-Impossible Values
            impossible_mask = np.zeros(n_vals, dtype=bool)
            impossible_reason = ""
            for rule in self.IMPOSSIBLE_RULES:
                if rule["matches"](col):
                    for i, v in enumerate(vals):
                        if rule["is_impossible"](v):
                            impossible_mask[i] = True
                    impossible_reason = rule["reason"]
                    break

            impossible_indices = non_null.index[impossible_mask].tolist()
            impossible_vals = vals[impossible_mask].tolist()
            n_impossible = len(impossible_indices)

            if n_impossible > 0:
                issue = Issue(
                    module_id=self.id,
                    column=col,
                    severity="high",
                    certainty="certain",
                    title=f"{col}: {n_impossible} domain-impossible value{'s' if n_impossible != 1 else ''} found",
                    description=(
                        f"Found {n_impossible} value{'s' if n_impossible != 1 else ''} ({n_impossible / total_rows:.1%}) "
                        f"violating domain physical constraints ({impossible_reason})."
                    ),
                    evidence={
                        "subtype": "impossible_values",
                        "count": n_impossible,
                        "pct": n_impossible / total_rows,
                        "row_indices": impossible_indices,
                        "sample_values": impossible_vals[:10],
                        "impossible_reason": impossible_reason,
                    },
                )
                issues.append(issue)

            # 4. Filter out impossible values to analyze underlying distribution
            valid_mask = ~impossible_mask
            valid_vals = vals[valid_mask]
            if len(valid_vals) < 5:
                continue

            valid_indices = non_null.index[valid_mask]

            # 5. Check for Unit Mix-ups (e.g. 100x or 1000x median jump)
            med, mad = compute_mad(valid_vals)
            unit_error_indices: List[int] = []
            unit_error_vals: List[float] = []
            median_ratio = 1.0

            if med > 1.0:
                for idx, v in zip(valid_indices, valid_vals):
                    ratio = v / med
                    # Check order-of-magnitude jump: ~100x or ~1000x
                    if (70.0 <= ratio <= 130.0) or (700.0 <= ratio <= 1300.0):
                        unit_error_indices.append(idx)
                        unit_error_vals.append(v)
                        median_ratio = ratio

            # Unit errors must be a small anomaly (< 3% of rows)
            n_unit = len(unit_error_indices)
            if 0 < n_unit <= max(5, int(0.03 * total_rows)):
                issue = Issue(
                    module_id=self.id,
                    column=col,
                    severity="medium",
                    certainty="possible",
                    title=f"{col}: Possible unit mix-up ({n_unit} value{'s' if n_unit != 1 else ''})",
                    description=(
                        f"Detected {n_unit} value{'s' if n_unit != 1 else ''} recorded at ~{median_ratio:,.0f}x "
                        f"the column median, strongly suggesting a unit of measurement error."
                    ),
                    evidence={
                        "subtype": "unit_mixup",
                        "count": n_unit,
                        "pct": n_unit / total_rows,
                        "row_indices": unit_error_indices,
                        "sample_values": unit_error_vals[:5],
                        "median_ratio": median_ratio,
                    },
                )
                issues.append(issue)

            # 6. Statistical Distribution Analysis: Skewness, IQR, MAD, and Percentiles
            skew = compute_skewness(valid_vals)
            is_skewed = abs(skew) > 1.0

            q25 = float(np.percentile(valid_vals, 25))
            q75 = float(np.percentile(valid_vals, 75))
            iqr = q75 - q25

            p1 = float(np.percentile(valid_vals, 1))
            p99 = float(np.percentile(valid_vals, 99))

            iqr_lower = q25 - 1.5 * iqr
            iqr_upper = q75 + 1.5 * iqr
            iqr_extreme_upper = q75 + 3.0 * iqr
            iqr_extreme_lower = q25 - 3.0 * iqr

            # Determine extreme tail points excluding unit errors
            clean_eval_mask = ~np.isin(valid_indices, unit_error_indices)
            eval_vals = valid_vals[clean_eval_mask]
            eval_indices = valid_indices[clean_eval_mask]

            if len(eval_vals) < 5:
                continue

            extreme_outlier_indices: List[int] = []
            extreme_outlier_vals: List[float] = []

            if is_skewed:
                # Skewed continuous feature:
                # Standard IQR over-flags legitimate log-normal/Pareto tails.
                # Use robust MAD when non-zero; fall back to positive-tail IQR on zero-inflated data.
                if mad > 1e-9:
                    mod_z = 0.6745 * np.abs(eval_vals - med) / mad
                    skew_outliers = mod_z > 8.0
                    if np.sum(skew_outliers) > 0 and np.sum(skew_outliers) / total_rows <= 0.05:
                        extreme_outlier_indices = eval_indices[skew_outliers].tolist()
                        extreme_outlier_vals = eval_vals[skew_outliers].tolist()
                elif iqr > 1e-9:
                    extreme_mask = (eval_vals < iqr_extreme_lower) | (eval_vals > iqr_extreme_upper)
                    flag_count = int(np.sum(extreme_mask))
                    if 0 < flag_count <= int(0.05 * total_rows):
                        extreme_outlier_indices = eval_indices[extreme_mask].tolist()
                        extreme_outlier_vals = eval_vals[extreme_mask].tolist()
            else:
                # Normal or approximately symmetric feature:
                # Flag extreme tails beyond 3.0 * IQR (or extreme 1%/99% percentile tails)
                if iqr > 1e-9:
                    extreme_mask = (eval_vals < iqr_extreme_lower) | (eval_vals > iqr_extreme_upper)
                    flag_count = np.sum(extreme_mask)
                    # For normal clean distribution, flags must remain <= 1%
                    if flag_count > 0:
                        extreme_outlier_indices = eval_indices[extreme_mask].tolist()
                        extreme_outlier_vals = eval_vals[extreme_mask].tolist()

            n_extremes = len(extreme_outlier_indices)
            if n_extremes > 0:
                # Severity: medium if extreme points or substantial tail, low otherwise
                sev: SeverityLevel = "medium" if n_extremes >= 5 or any(abs(v - med) > 4 * (iqr if iqr > 0 else 1) for v in extreme_outlier_vals) else "low"
                issue = Issue(
                    module_id=self.id,
                    column=col,
                    severity=sev,
                    certainty="possible",
                    title=f"{col}: {n_extremes} extreme statistical outlier{'s' if n_extremes != 1 else ''}",
                    description=(
                        f"Found {n_extremes} extreme tail values ({n_extremes / total_rows:.1%}) "
                        f"beyond statistical distribution thresholds."
                    ),
                    evidence={
                        "subtype": "extreme_tail",
                        "count": n_extremes,
                        "pct": n_extremes / total_rows,
                        "row_indices": extreme_outlier_indices,
                        "sample_values": extreme_outlier_vals[:10],
                        "is_skewed": is_skewed,
                        "skew": skew,
                        "median": med,
                        "mad": mad,
                        "bounds": {
                            "iqr_lower": iqr_lower,
                            "iqr_upper": iqr_upper,
                            "iqr_extreme_lower": iqr_extreme_lower,
                            "iqr_extreme_upper": iqr_extreme_upper,
                            "p1": p1,
                            "p99": p99,
                        },
                    },
                )
                issues.append(issue)

        # Collect all univariately flagged rows before running multivariate anomaly check
        univariate_flagged_rows: set = set()
        for existing in issues:
            ev_ex = existing.evidence or {}
            for ridx in ev_ex.get("row_indices", []):
                univariate_flagged_rows.add(ridx)

        mv_issue = self._detect_multivariate_anomalies(
            df,
            target_col=target_col,
            already_flagged=univariate_flagged_rows,
            random_seed=ctx.random_seed if ctx else 42,
        )
        if mv_issue is not None:
            issues.append(mv_issue)

        return issues

    def _detect_multivariate_anomalies(
        self,
        df: pd.DataFrame,
        target_col: Optional[str],
        already_flagged: set,
        random_seed: int = 42,
    ) -> Optional[Issue]:
        """
        Detect joint-feature anomalies invisible to single-column checks using
        IsolationForest + LocalOutlierFactor consensus on robustly scaled continuous columns.
        """
        n_rows = len(df)
        if n_rows < 50:
            return None

        id_pat = re.compile(r"^(?:id|uuid|guid)$|.*(?:_|-)(?:id|uuid|guid)$")
        mv_cols: List[str] = []
        for col in df.columns:
            if col == target_col or id_pat.match(str(col).lower()):
                continue
            s = df[col]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 15:
                mv_cols.append(col)

        if len(mv_cols) < 2:
            return None
        if len(mv_cols) > 12:
            mv_cols = mv_cols[:12]

        X = pd.DataFrame(index=df.index)
        for c in mv_cols:
            vals = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            clean = vals.dropna()
            if clean.empty:
                continue
            med = float(clean.median())
            mad_scaled = float(np.median(np.abs(clean - med))) * 1.4826
            std = float(clean.std())
            scale = mad_scaled if mad_scaled > 1e-9 else (std if std > 1e-9 else 1.0)
            X[c] = (vals.fillna(med) - med) / scale

        if X.shape[1] < 2:
            return None

        try:
            from sklearn.ensemble import IsolationForest
            from sklearn.neighbors import LocalOutlierFactor

            X_arr = X.to_numpy(dtype=float)
            # Fit on up to 3000 deterministic rows for sub-100ms scaling
            if len(X_arr) > 3000:
                rng = np.random.default_rng(random_seed)
                fit_idx = rng.choice(len(X_arr), size=3000, replace=False)
                X_fit = X_arr[fit_idx]
            else:
                X_fit = X_arr

            iso = IsolationForest(contamination="auto", random_state=random_seed)
            iso.fit(X_fit)
            iso_scores = -iso.score_samples(X_arr)
            med_iso = float(np.median(iso_scores))
            mad_iso = float(np.median(np.abs(iso_scores - med_iso))) * 1.4826
            z_iso = (iso_scores - med_iso) / max(mad_iso, 1e-6)

            n_neighbors = min(20, max(5, len(X_fit) // 10))
            lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=(len(X_arr) > 3000))
            lof.fit(X_fit)
            if len(X_arr) > 3000:
                lof_scores = -lof.score_samples(X_arr)
            else:
                lof_scores = -lof.negative_outlier_factor_

            consensus_mask = (z_iso > 6.0) & (lof_scores > 2.5)
            candidate_indices = [
                int(df.index[i])
                for i in np.where(consensus_mask)[0]
                if int(df.index[i]) not in already_flagged
            ] if pd.api.types.is_integer_dtype(df.index) else [
                df.index[i]
                for i in np.where(consensus_mask)[0]
                if df.index[i] not in already_flagged
            ]
        except Exception:
            return None

        n_mv = len(candidate_indices)
        if n_mv == 0 or n_mv > max(5, int(0.03 * n_rows)):
            return None

        pos_mask = df.index.isin(candidate_indices)
        sample_vals = df.loc[pos_mask, mv_cols[:4]].head(5).to_dict(orient="records")
        return Issue(
            module_id=self.id,
            column="__multivariate__",
            severity="medium",
            certainty="possible",
            title=f"Multivariate Anomalies: {n_mv} joint-feature outlier{'s' if n_mv != 1 else ''}",
            description=(
                f"IsolationForest and Local Outlier Factor consensus detected {n_mv} record{'s' if n_mv != 1 else ''} "
                f"({n_mv / n_rows:.1%}) with unusual combinations across {len(mv_cols)} numeric features."
            ),
            evidence={
                "subtype": "multivariate_anomaly",
                "columns": mv_cols,
                "count": n_mv,
                "pct": n_mv / n_rows,
                "row_indices": candidate_indices,
                "sample_values": sample_vals,
                "max_iso_z": round(float(np.max(z_iso[pos_mask])), 2),
                "max_lof": round(float(np.max(lof_scores[pos_mask])), 2),
            },
        )
