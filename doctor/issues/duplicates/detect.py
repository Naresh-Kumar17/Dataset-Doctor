"""
Dataset Doctor: Duplicates Detector.
Detects:
1. Exact duplicate rows (count, percent, affected rows).
2. Near-duplicate rows (casing, whitespace, float tolerance, and blocked fuzzy text similarity).
3. Conflicting duplicate rows (identical features, different target labels).
4. Duplicate identifiers in ID-like columns.
5. Pre-balanced dataset warning (50/50 class ratio with repeated minority feature vectors).
6. Cross-split duplicate leakage helper between train and test partitions.
Implements the Detector interface from doctor/base.py.
"""
import difflib
import re as _re
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

from doctor.base import CertaintyLevel, DetectionContext, Detector, Issue, SeverityLevel
from doctor.issues.duplicates.explain import explain_duplicates_issue


class DuplicateDetector(Detector):
    """
    Scans a DataFrame for exact duplicates, near duplicates, conflicting labels,
    and synthetic pre-balancing.
    """
    id = "duplicates"

    def detect(self, df: pd.DataFrame, ctx: Optional[DetectionContext] = None) -> List[Issue]:
        issues: List[Issue] = []
        if df.empty or len(df) == 0:
            return issues

        target_col = ctx.target_column if ctx else None
        total_rows = len(df)

        # ---------------------------------------------------------------------
        # 1. Exact Duplicate Rows
        # ---------------------------------------------------------------------
        exact_surplus_mask = df.duplicated(keep="first")
        exact_all_mask = df.duplicated(keep=False)
        surplus_count = int(exact_surplus_mask.sum())
        total_involved = int(exact_all_mask.sum())

        if surplus_count > 0:
            pct = round((surplus_count / total_rows) * 100, 2)
            severity: SeverityLevel = "high" if (pct > 10.0 or surplus_count >= 50) else "medium"
            surplus_indices = df.index[exact_surplus_mask].tolist()

            evidence = {
                "kind": "exact",
                "total_rows": total_rows,
                "surplus_copies": surplus_count,
                "total_involved_rows": total_involved,
                "duplicate_pct": pct,
                "affected_row_indices": surplus_indices[:100],  # store first 100 for display
            }

            desc = explain_duplicates_issue(evidence, kind="exact")
            issues.append(
                Issue(
                    module_id=self.id,
                    column=None,
                    severity=severity,
                    certainty="certain",
                    title="Exact duplicate rows detected",
                    description=desc,
                    evidence=evidence,
                )
            )

        # ---------------------------------------------------------------------
        # 2. Conflicting Duplicates (identical features, differing target)
        # ---------------------------------------------------------------------
        if target_col and target_col in df.columns and len(df.columns) > 1:
            feature_cols = [c for c in df.columns if c != target_col]
            # Identify rows with identical feature values
            feat_dup_mask = df.duplicated(subset=feature_cols, keep=False)
            if feat_dup_mask.any():
                feat_dups = df[feat_dup_mask]
                # Group by features to check if target has multiple distinct values
                conflicting_indices: List[int] = []
                conflicting_groups = 0

                # Use transform to check nunique per group efficiently (include NaN features cleanly)
                target_nunique_per_group = feat_dups.groupby(feature_cols, dropna=False)[target_col].transform("nunique")
                is_conflicting_row = target_nunique_per_group > 1
                if is_conflicting_row.any():
                    conflicting_df = feat_dups[is_conflicting_row]
                    conflicting_indices = conflicting_df.index.tolist()
                    conflicting_groups = int(conflicting_df.groupby(feature_cols, dropna=False).ngroups)

                if conflicting_indices:
                    evidence_conf = {
                        "kind": "conflicting",
                        "total_rows": total_rows,
                        "conflicting_rows_count": len(conflicting_indices),
                        "conflicting_pairs_count": conflicting_groups,
                        "target_column": target_col,
                        "affected_row_indices": conflicting_indices[:100],
                    }
                    desc_conf = explain_duplicates_issue(evidence_conf, kind="conflicting")
                    issues.append(
                        Issue(
                            module_id=self.id,
                            column=target_col,
                            severity="high",  # Conflicting targets are always high severity
                            certainty="certain",
                            title=f"Conflicting duplicate rows (identical features, different '{target_col}')",
                            description=desc_conf,
                            evidence=evidence_conf,
                        )
                    )

        # ---------------------------------------------------------------------
        # 3. Near-Duplicate Rows (casing, whitespace, float tolerance, fuzzy text)
        # ---------------------------------------------------------------------
        df_norm = self._normalize_dataframe_for_near_check(df)
        norm_surplus_mask = df_norm.duplicated(keep="first")
        # Near duplicates are surplus in normalized data but NOT exact duplicates in original data
        near_surplus_mask = norm_surplus_mask & (~exact_surplus_mask)
        near_indices = list(df.index[near_surplus_mask])
        variation_types: List[str] = ["case / whitespace / rounding"] if near_indices else []

        extra_near_idx, extra_vars = self._detect_extended_near_duplicates(
            df_norm=df_norm,
            raw_df=df,
            already_surplus_mask=(exact_surplus_mask | near_surplus_mask),
            target_col=target_col,
        )
        if extra_near_idx:
            seen_idx = set(near_indices)
            for idx in extra_near_idx:
                if idx not in seen_idx:
                    near_indices.append(idx)
                    seen_idx.add(idx)
            for vt in extra_vars:
                if vt not in variation_types:
                    variation_types.append(vt)

        near_count = len(near_indices)

        if near_count > 0:
            evidence_near = {
                "kind": "near",
                "total_rows": total_rows,
                "near_duplicate_count": near_count,
                "variation_types": variation_types,
                "affected_row_indices": near_indices[:100],
            }
            desc_near = explain_duplicates_issue(evidence_near, kind="near")
            issues.append(
                Issue(
                    module_id=self.id,
                    column=None,
                    severity="medium",
                    certainty="possible",  # Near duplicates are strictly classified as possible
                    title="Near-duplicate rows detected",
                    description=desc_near,
                    evidence=evidence_near,
                )
            )

        # ---------------------------------------------------------------------
        # 4. Duplicate IDs in ID-like Columns
        # ---------------------------------------------------------------------
        import re as _re
        id_name_pattern = _re.compile(r"^(?:id|uuid|guid)$|.*(?:_|-)(?:id|uuid|guid)$")
        for col in df.columns:
            col_lower = str(col).lower()
            is_id_named = bool(id_name_pattern.match(col_lower))
            if is_id_named:
                id_dup_mask = df[col].duplicated(keep="first")
                id_dup_cnt = int(id_dup_mask.sum())
                # Only flag if there are duplicates and it behaves as an identifier (> 50% unique values)
                if id_dup_cnt > 0 and (df[col].nunique() / total_rows) > 0.5:
                    evidence_id = {
                        "kind": "id",
                        "column": col,
                        "duplicate_id_count": id_dup_cnt,
                        "unique_count": int(df[col].nunique()),
                        "total_rows": total_rows,
                        "affected_row_indices": df.index[id_dup_mask].tolist()[:50],
                    }
                    desc_id = explain_duplicates_issue(evidence_id, kind="id")
                    issues.append(
                        Issue(
                            module_id=self.id,
                            column=col,
                            severity="high",
                            certainty="certain",
                            title=f"Duplicate unique identifiers in '{col}'",
                            description=desc_id,
                            evidence=evidence_id,
                        )
                    )

        # ---------------------------------------------------------------------
        # 5. Pre-Balanced Dataset Warning
        # ---------------------------------------------------------------------
        if target_col and target_col in df.columns:
            target_series = df[target_col].dropna()
            # Check if binary or low-cardinality discrete target
            val_counts = target_series.value_counts(normalize=True)
            if len(val_counts) == 2:
                share0 = float(val_counts.iloc[0])
                share1 = float(val_counts.iloc[1])
                is_balanced_50_50 = abs(share0 - 0.50) <= 0.03  # 47% to 53%
                if is_balanced_50_50:
                    feature_cols = [c for c in df.columns if c != target_col]
                    class0_val = val_counts.index[0]
                    class1_val = val_counts.index[1]

                    df_c0 = df[df[target_col] == class0_val]
                    df_c1 = df[df[target_col] == class1_val]

                    dup_c0 = int(df_c0.duplicated(subset=feature_cols, keep="first").sum())
                    dup_c1 = int(df_c1.duplicated(subset=feature_cols, keep="first").sum())

                    # If one class has multiple repeated rows (> 10 or > 10% of class size)
                    # while being 50/50 balanced, this is synthetic oversampling leakage
                    max_dup = max(dup_c0, dup_c1)
                    if max_dup >= 10:
                        repeated_class = class0_val if dup_c0 > dup_c1 else class1_val
                        evidence_pb = {
                            "kind": "pre_balanced",
                            "target_column": target_col,
                            "target_ratio_str": f"{share0*100:.1f}% / {share1*100:.1f}%",
                            "repeated_minority_rows": max_dup,
                            "oversampled_class": str(repeated_class),
                            "class0_duplicates": dup_c0,
                            "class1_duplicates": dup_c1,
                            "total_rows": total_rows,
                        }
                        desc_pb = explain_duplicates_issue(evidence_pb, kind="pre_balanced")
                        issues.append(
                            Issue(
                                module_id=self.id,
                                column=target_col,
                                severity="high",
                                certainty="possible",
                                title="Suspicious pre-balancing detected (possible test leakage)",
                                description=desc_pb,
                                evidence=evidence_pb,
                            )
                        )

        return issues

    def _normalize_dataframe_for_near_check(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalizes string columns (lowercase, strip whitespace) and float columns
        (rounded to 4 decimals) to uncover near-duplicate records.
        """
        df_norm = pd.DataFrame(index=df.index)
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_string_dtype(s.dtype) or s.dtype == object:
                df_norm[col] = s.astype(str).str.strip().str.lower()
            elif pd.api.types.is_float_dtype(s.dtype):
                df_norm[col] = s.round(4)
            else:
                df_norm[col] = s
        return df_norm

    def _detect_extended_near_duplicates(
        self,
        df_norm: pd.DataFrame,
        raw_df: pd.DataFrame,
        already_surplus_mask: pd.Series,
        target_col: Optional[str] = None,
    ) -> Tuple[List[Any], List[str]]:
        """
        Detect additional near-duplicates via:
        1. Scale-invariant continuous float tolerance within exact anchor groups.
        2. Blocked fuzzy text similarity when differing strings preserve identical numeric digits.
        """
        n_rows = len(df_norm)
        if n_rows < 2 or n_rows > 5000:
            return [], []

        work = df_norm.loc[~already_surplus_mask]
        if len(work) < 2:
            return [], []

        id_pat = _re.compile(r"^(?:id|uuid|guid)$|.*(?:_|-)(?:id|uuid|guid)$")
        float_cols = [
            c for c in raw_df.columns
            if c != target_col
            and not id_pat.match(str(c).lower())
            and pd.api.types.is_float_dtype(raw_df[c].dtype)
            and raw_df[c].dropna().std() > 1e-8
            and raw_df[c].nunique() > 10
        ]
        str_cols = [
            c for c in raw_df.columns
            if c != target_col
            and not id_pat.match(str(c).lower())
            and (pd.api.types.is_string_dtype(raw_df[c].dtype) or raw_df[c].dtype == object)
            and raw_df[c].nunique() > 2
        ]

        found_indices: List[Any] = []
        found_set: Set[Any] = set()
        variations: List[str] = []

        # 1. Scale-invariant float tolerance within exact non-float anchor groups
        non_float_cols = [c for c in raw_df.columns if c not in float_cols]
        if float_cols and non_float_cols:
            scales = {c: float(raw_df[c].dropna().std()) for c in float_cols}
            grouped = work.groupby(non_float_cols, dropna=False, sort=False)
            for _, grp_idx in grouped.groups.items():
                if not (2 <= len(grp_idx) <= 40):
                    continue
                idx_list = list(grp_idx)
                sub_f = raw_df.loc[idx_list, float_cols].to_numpy(dtype=float)
                std_vec = np.asarray([scales[c] for c in float_cols], dtype=float)
                seen_pair_drop: Set[Any] = set()
                for i in range(len(idx_list)):
                    if idx_list[i] in seen_pair_drop:
                        continue
                    for j in range(i + 1, len(idx_list)):
                        if idx_list[j] in seen_pair_drop:
                            continue
                        diffs = np.abs(sub_f[i] - sub_f[j])
                        # Ignore rows where any column NaN status disagrees
                        if np.any(np.isnan(sub_f[i]) != np.isnan(sub_f[j])):
                            continue
                        valid_d = np.where(np.isnan(sub_f[i]), 0.0, diffs / std_vec)
                        if float(np.max(valid_d)) <= 0.015:
                            seen_pair_drop.add(idx_list[j])
                            if idx_list[j] not in found_set:
                                found_indices.append(idx_list[j])
                                found_set.add(idx_list[j])
                            if "numeric tolerance" not in variations:
                                variations.append("numeric tolerance")

        # 2. Blocked fuzzy text near-duplicates (requires at least 2 anchor columns so unrelated entities never match)
        for text_col in str_cols:
            anchor_cols = [c for c in raw_df.columns if c != text_col]
            if len(anchor_cols) < 2:
                continue
            grouped = work.groupby(anchor_cols, dropna=False, sort=False)
            for _, grp_idx in grouped.groups.items():
                if not (2 <= len(grp_idx) <= 30):
                    continue
                idx_list = list(grp_idx)
                texts = [str(work.at[ridx, text_col]) for ridx in idx_list]
                digits = [_re.findall(r"\d+", t) for t in texts]
                for i in range(len(idx_list)):
                    if len(texts[i]) < 4:
                        continue
                    for j in range(i + 1, len(idx_list)):
                        if idx_list[j] in found_set or len(texts[j]) < 4:
                            continue
                        if texts[i] == texts[j] or digits[i] != digits[j]:
                            continue
                        ratio = difflib.SequenceMatcher(None, texts[i], texts[j]).ratio()
                        if ratio >= 0.88:
                            toks_i = set(texts[i].split())
                            toks_j = set(texts[j].split())
                            jaccard = len(toks_i & toks_j) / max(1, len(toks_i | toks_j))
                            if jaccard >= 0.50 or ratio >= 0.90:
                                found_indices.append(idx_list[j])
                                found_set.add(idx_list[j])
                                if "fuzzy text similarity" not in variations:
                                    variations.append("fuzzy text similarity")

        return found_indices, variations

    def detect_cross_split_duplicates(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        exclude_cols: Optional[List[str]] = None,
    ) -> Optional[Issue]:
        """
        Detect exact or normalized feature overlaps between train and test partitions
        that leak memorized observations into evaluation metrics.
        """
        if train_df.empty or test_df.empty:
            return None

        excluded = set(exclude_cols or [])
        shared_cols = [c for c in train_df.columns if c in test_df.columns and c not in excluded]
        if not shared_cols:
            return None

        tr_norm = self._normalize_dataframe_for_near_check(train_df[shared_cols])
        te_norm = self._normalize_dataframe_for_near_check(test_df[shared_cols])

        tr_hashes = set(pd.util.hash_pandas_object(tr_norm, index=False).tolist())
        te_hash_series = pd.util.hash_pandas_object(te_norm, index=False)
        overlap_mask = te_hash_series.isin(tr_hashes)
        overlap_cnt = int(overlap_mask.sum())
        if overlap_cnt == 0:
            return None

        overlap_pct = round((overlap_cnt / max(1, len(test_df))) * 100.0, 2)
        evidence = {
            "kind": "cross_split_leakage",
            "overlap_count": overlap_cnt,
            "overlap_pct": overlap_pct,
            "test_total_rows": len(test_df),
            "test_row_indices": test_df.index[overlap_mask].tolist()[:100],
            "columns_checked": shared_cols,
        }
        return Issue(
            module_id=self.id,
            column=None,
            severity="high",
            certainty="certain",
            title=f"Cross-split duplicate leakage: {overlap_cnt} overlapping test rows",
            description=explain_duplicates_issue(evidence, kind="cross_split_leakage"),
            evidence=evidence,
        )
