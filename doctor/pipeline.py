"""
Dataset Doctor: Remediation Pipeline & Decision Log.
Rules:
- Maintains a sequential audit trail of decisions made by user or recommended automation.
- Stores fitted transformers (learned strictly from train) for reproducibility.
- Exports a standalone reproduce.py script that replays the
  data cleaning sequence with learned parameters.
"""
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import re
from doctor.base import Decision
from doctor.issues.nulls.fix import NullFixer
from doctor.issues.duplicates.fix import DuplicateFixer
from doctor.issues.types.fix import TypeFixer
from doctor.issues.outliers.fix import OutlierFixer
from doctor.issues.imbalance.fix import ImbalanceFixer
from doctor.issues.leakage.fix import LeakageFixer


@dataclass
class PipelineStep:
    """A fitted transformation step in the remediation pipeline."""
    step_id: str
    issue_id: str
    column: Optional[str]
    option_id: str
    decided_by: str
    fitted_params: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())




CANONICAL_ORDER = [
    "types",
    "nulls",
    "duplicates",
    "outliers",
    "imbalance",
    "leakage",
]


def get_stage_index(issue_id: str) -> int:
    """Returns canonical execution index for a given diagnostic issue category."""
    iss = (issue_id or "").lower()
    if iss.startswith("type"):
        return 0
    if iss.startswith("null"):
        return 1
    if iss.startswith("dup"):
        return 2
    if iss.startswith("outlier"):
        return 3
    if iss.startswith("imbalance"):
        return 4
    if iss.startswith("leak"):
        return 5
    return 99


class RemediationPipeline:
    """
    Manages the sequential execution, decision logging, and export of dataset remediations.
    """
    def __init__(self):
        self.decisions: List[Decision] = []
        self.steps: List[PipelineStep] = []
        self._null_fixer = NullFixer()
        self._duplicate_fixer = DuplicateFixer()
        self._type_fixer = TypeFixer()
        self._outlier_fixer = OutlierFixer()
        self._imbalance_fixer = ImbalanceFixer()
        self._leakage_fixer = LeakageFixer()

    def record_decision(self, decision: Decision, train_df: Optional[pd.DataFrame] = None) -> PipelineStep:
        """
        Records a decision and fits its transformer on train_df if provided.
        """
        fitted = {}
        if train_df is not None:
            curr_train = self.transform(train_df) if len(self.steps) > 0 else train_df
            if decision.issue_id.startswith("null") or decision.issue_id == "null_fixer":
                fitted = self._null_fixer.fit(curr_train, decision)
            elif decision.issue_id == "duplicates" or decision.issue_id.startswith("dup"):
                fitted = self._duplicate_fixer.fit(curr_train, decision)
            elif decision.issue_id == "types" or decision.issue_id.startswith("type"):
                fitted = self._type_fixer.fit(curr_train, decision)
            elif decision.issue_id == "outliers" or decision.issue_id.startswith("outlier"):
                fitted = self._outlier_fixer.fit(curr_train, decision)
            elif decision.issue_id == "imbalance" or decision.issue_id.startswith("imbalance"):
                fitted = self._imbalance_fixer.fit(curr_train, decision)
            elif decision.issue_id == "leakage" or decision.issue_id.startswith("leak"):
                fitted = self._leakage_fixer.fit(curr_train, decision)

        step = PipelineStep(
            step_id=f"step_{len(self.steps) + 1}",
            issue_id=decision.issue_id,
            column=decision.column,
            option_id=decision.option_id,
            decided_by=decision.decided_by,
            fitted_params=fitted,
            timestamp=decision.timestamp,
        )
        self.decisions.append(decision)
        self.steps.append(step)
        return step

    def add_step(self, step: PipelineStep) -> None:
        """Appends a pre-configured PipelineStep directly to the pipeline."""
        self.steps.append(step)

    def transform(self, df: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:
        """
        Applies all fitted pipeline steps in sequential order.
        """
        df_curr = df.copy()
        for step in self.steps:
            if step.fitted_params is not None:
                if step.issue_id.startswith("null"):
                    df_curr = self._null_fixer.transform(df_curr, step.fitted_params, is_test=is_test)
                elif step.issue_id == "duplicates" or step.issue_id.startswith("dup"):
                    df_curr = self._duplicate_fixer.transform(df_curr, step.fitted_params, is_test=is_test)
                elif step.issue_id == "types" or step.issue_id.startswith("type"):
                    df_curr = self._type_fixer.transform(df_curr, step.fitted_params, is_test=is_test)
                elif step.issue_id == "outliers" or step.issue_id.startswith("outlier"):
                    temp_dec = Decision(
                        issue_id=step.issue_id,
                        column=step.column,
                        option_id=step.option_id,
                        params=step.fitted_params,
                        decided_by=step.decided_by,
                    )
                    df_curr = self._outlier_fixer.transform(df_curr, temp_dec, step.fitted_params, is_test=is_test)
                elif step.issue_id == "imbalance" or step.issue_id.startswith("imbalance"):
                    temp_dec = Decision(
                        issue_id=step.issue_id,
                        column=step.column,
                        option_id=step.option_id,
                        params=step.fitted_params,
                        decided_by=step.decided_by,
                    )
                    df_curr = self._imbalance_fixer.transform(df_curr, temp_dec, step.fitted_params, is_test=is_test)
                elif step.issue_id == "leakage" or step.issue_id.startswith("leak"):
                    temp_dec = Decision(
                        issue_id=step.issue_id,
                        column=step.column,
                        option_id=step.option_id,
                        params=step.fitted_params,
                        decided_by=step.decided_by,
                    )
                    df_curr = self._leakage_fixer.transform(df_curr, temp_dec, step.fitted_params, is_test=is_test)
        return df_curr

    def is_canonical_order(self) -> bool:
        """Checks if recorded steps follow strict canonical causal execution order."""
        indices = [get_stage_index(s.issue_id) for s in self.steps]
        return all(indices[i] <= indices[i + 1] for i in range(len(indices) - 1))

    def reorder_to_canonical(self) -> None:
        """Sorts pipeline steps into strict canonical causal order while preserving intra-stage order."""
        self.steps.sort(key=lambda s: get_stage_index(s.issue_id))

    def validate_ordering(self) -> Dict[str, Any]:
        """Validates current step sequence against canonical causal order and returns any violations."""
        violations = []
        for i in range(len(self.steps) - 1):
            curr_idx = get_stage_index(self.steps[i].issue_id)
            next_idx = get_stage_index(self.steps[i + 1].issue_id)
            if curr_idx > next_idx:
                violations.append({
                    "step_before": self.steps[i].step_id,
                    "issue_before": self.steps[i].issue_id,
                    "step_after": self.steps[i + 1].step_id,
                    "issue_after": self.steps[i + 1].issue_id,
                    "reason": f"Stage '{self.steps[i].issue_id}' must not execute before '{self.steps[i + 1].issue_id}'.",
                })
        return {
            "is_valid": len(violations) == 0,
            "violations": violations,
            "canonical_order": CANONICAL_ORDER,
        }

    def compare_before_after(
        self,
        raw_df: pd.DataFrame,
        cleaned_df: pd.DataFrame,
        target_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Produces comprehensive side-by-side audit report comparing raw data to cleaned pipeline output.
        """
        raw_nulls = int(raw_df.isna().sum().sum())
        clean_nulls = int(cleaned_df.isna().sum().sum())
        raw_dups = int(raw_df.duplicated().sum())
        clean_dups = int(cleaned_df.duplicated().sum())

        dropped_cols = [c for c in raw_df.columns if c not in cleaned_df.columns]
        added_cols = [c for c in cleaned_df.columns if c not in raw_df.columns]

        class_dist_raw = None
        class_dist_clean = None
        if target_column and target_column in raw_df.columns and target_column in cleaned_df.columns:
            class_dist_raw = raw_df[target_column].value_counts(normalize=True).round(4).to_dict()
            class_dist_clean = cleaned_df[target_column].value_counts(normalize=True).round(4).to_dict()

        return {
            "raw_shape": list(raw_df.shape),
            "cleaned_shape": list(cleaned_df.shape),
            "rows_delta": len(cleaned_df) - len(raw_df),
            "cols_delta": len(cleaned_df.columns) - len(raw_df.columns),
            "nulls_before": raw_nulls,
            "nulls_after": clean_nulls,
            "nulls_eliminated": raw_nulls - clean_nulls,
            "duplicates_before": raw_dups,
            "duplicates_after": clean_dups,
            "duplicates_eliminated": raw_dups - clean_dups,
            "dropped_columns": dropped_cols,
            "added_columns": added_cols,
            "target_distribution_before": class_dist_raw,
            "target_distribution_after": class_dist_clean,
            "is_canonical": self.is_canonical_order(),
            "total_steps": len(self.steps),
        }

    def get_decision_log(self) -> List[Dict[str, Any]]:
        """Returns JSON-serializable decision audit trail."""
        return [
            {
                "step_id": s.step_id,
                "column": s.column,
                "option_id": s.option_id,
                "decided_by": s.decided_by,
                "timestamp": s.timestamp,
                "fitted_params": dict(s.fitted_params),
            }
            for s in self.steps
        ]

    def export_reproduce_code(self, raw_data_path: str = "data.csv", canonical_order: bool = True) -> str:
        """
        Generates standalone, executable Python script reproduce.py.
        """
        lines = [
            '"""',
            'Auto-generated by Dataset Doctor: Reproducible Data Cleaning Pipeline.',
            f'Generated on: {datetime.now().isoformat()}',
            '"""',
            'import pandas as pd',
            'import numpy as np',
            'import re',
            '',
            'def clean_dataset(df: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:',
            '    """Applies the exact cleaning decisions learned during Dataset Doctor diagnosis."""',
            '    data = df.copy()',
            '',
        ]

        steps_to_emit = sorted(self.steps, key=lambda st: get_stage_index(st.issue_id)) if canonical_order else self.steps
        for s in steps_to_emit:
            col = s.column
            opt = s.option_id
            params = s.fitted_params

            col_clean = re.sub(r"[\r\n]", "", str(col))
            opt_clean = re.sub(r"[\r\n]", "", str(opt))
            decided_clean = re.sub(r"[\r\n]", "", str(s.decided_by))
            step_clean = re.sub(r"[\r\n]", "", str(s.step_id))
            lines.append(f'    # Step: {step_clean} | Column: {col_clean} | Method: {opt_clean} | Decided by: {decided_clean}')
            if col and params.get("tokens_to_null"):
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(col)}] = data[{repr(col)}].replace({repr(params["tokens_to_null"])}, np.nan)')

            if s.issue_id.startswith("null") and opt == "drop_rows":
                fallback = params.get("test_fallback")
                fb_repr = repr(fallback)
                lines.append(f'    if not is_test:')
                lines.append(f'        data = data.dropna(subset=[{repr(col)}])')
                lines.append(f'    else:')
                lines.append(f'        data[{repr(col)}] = data[{repr(col)}].fillna({fb_repr})')

            elif s.issue_id.startswith("outlier") and opt == "drop_rows":
                if col == "__multivariate__":
                    drop_ids = params.get("drop_indices", [])
                    lines.append('    if not is_test:')
                    lines.append(f'        _mv_drop = set({repr(drop_ids)})')
                    lines.append('        if _mv_drop:')
                    lines.append('            data = data.loc[~data.index.isin(_mv_drop)].copy()')
                else:
                    lower = params.get("lower")
                    upper = params.get("upper")
                    lines.append('    if not is_test:')
                    lines.append(f'        if {repr(col)} in data.columns:')
                    lines.append(f'            data = data[data[{repr(col)}].isna() | ((data[{repr(col)}] >= {lower}) & (data[{repr(col)}] <= {upper}))].copy()')

            elif opt == "drop_column":
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data = data.drop(columns=[{repr(col)}])')

            elif opt in ("mean", "median", "mode", "constant", "missing_label"):
                fill_val = params.get("fill_value")
                val_repr = repr(fill_val)
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(col)}] = data[{repr(col)}].fillna({val_repr})')

            elif opt == "add_indicator":
                fill_val = params.get("fill_value")
                ind_col = params.get("indicator_col", f"{col}_was_missing")
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(ind_col)}] = data[{repr(col)}].isna().astype(int)')
                lines.append(f'        data[{repr(col)}] = data[{repr(col)}].fillna({repr(fill_val)})')

            elif opt == "ffill_interpolate":
                fallback = params.get("fallback")
                lines.append(f'    if {repr(col)} in data.columns:')
                numeric = params.get("is_numeric")
                if fallback is None:
                    fallback = 0.0 if numeric else "MISSING"
                lines.append('        if is_test:')
                lines.append(f'            data[{repr(col)}] = data[{repr(col)}].fillna({fallback!r})')
                lines.append('        else:')
                if numeric:
                    lines.append(f'            data[{repr(col)}] = data[{repr(col)}].interpolate(method="linear", limit_direction="both").ffill().bfill().fillna({fallback!r})')
                else:
                    lines.append(f'            data[{repr(col)}] = data[{repr(col)}].ffill().bfill().fillna({fallback!r})')

            elif opt == "knn":
                feat_cols = params.get("feature_cols", [])
                donor_X = params.get("donor_X", [])
                donor_y = params.get("donor_y", [])
                fallback = params.get("fallback_median", 0.0)
                pred_medians = params.get("pred_medians", {})
                pred_scales = params.get("pred_scales", {})
                k_val = int(params.get("n_neighbors", 5))
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        _knn_num = pd.to_numeric(data[{repr(col)}], errors="coerce").astype(float)')
                lines.append('        _knn_null = _knn_num.isna()')
                lines.append('        if _knn_null.any():')
                if feat_cols and donor_X and donor_y:
                    lines.append(f'            _feat_cols = {repr(feat_cols)}')
                    lines.append('            _avail = [c for c in _feat_cols if c in data.columns]')
                    lines.append(f'            _donor_X_all = np.array([[np.nan if v is None else v for v in r] for r in {repr(donor_X)}], dtype=float)')
                    lines.append(f'            _donor_y = np.asarray({repr(donor_y)}, dtype=float)')
                    lines.append(f'            _p_med = {repr(pred_medians)}')
                    lines.append(f'            _p_sc = {repr(pred_scales)}')
                    lines.append('            if not _avail:')
                    lines.append(f'                _knn_num = _knn_num.fillna({repr(fallback)})')
                    lines.append('            else:')
                    lines.append('                _c_idx = [_feat_cols.index(c) for c in _avail]')
                    lines.append('                _DX = _donor_X_all[:, _c_idx]')
                    lines.append('                _Dobs = ~np.isnan(_DX)')
                    lines.append('                _Dc = np.where(_Dobs, _DX, 0.0)')
                    lines.append('                _Q = np.column_stack([((pd.to_numeric(data.loc[_knn_null, c], errors="coerce").to_numpy(dtype=float) - float(_p_med.get(c, 0.0))) / (float(_p_sc.get(c, 1.0)) or 1.0)) for c in _avail])')
                    lines.append('                _preds = np.empty(len(_Q), dtype=float)')
                    lines.append(f'                _k_eff = max(1, min({k_val}, len(_donor_y)))')
                    lines.append('                for _i, _qrow in enumerate(_Q):')
                    lines.append('                    _qobs = ~np.isnan(_qrow)')
                    lines.append('                    _com = _Dobs & _qobs[None, :]')
                    lines.append('                    _cnt = _com.sum(axis=1)')
                    lines.append('                    _vd = _cnt > 0')
                    lines.append('                    if not _qobs.any() or not _vd.any():')
                    lines.append(f'                        _preds[_i] = float({repr(fallback)})')
                    lines.append('                    else:')
                    lines.append('                        _diff = np.where(_com[_vd], _Dc[_vd] - np.where(_qobs, _qrow, 0.0)[None, :], 0.0)')
                    lines.append('                        _dist = np.sqrt((_diff ** 2).sum(axis=1) / _cnt[_vd])')
                    lines.append('                        _ti = np.argsort(_dist)[:_k_eff]')
                    lines.append('                        _td = _dist[_ti]; _ty = _donor_y[_vd][_ti]')
                    lines.append('                        _preds[_i] = float(np.mean(_ty[_td <= 1e-12])) if np.any(_td <= 1e-12) else float(np.sum((1.0 / _td) * _ty) / np.sum(1.0 / _td))')
                    lines.append('                _knn_num.loc[_knn_null] = _preds')
                else:
                    lines.append(f'            _knn_num = _knn_num.fillna({repr(fallback)})')
                lines.append(f'        data[{repr(col)}] = _knn_num')

            elif opt == "iterative":
                feat_cols = params.get("feature_cols", [])
                coef = params.get("coef", [])
                intercept = params.get("intercept", params.get("fallback_median", 0.0))
                fallback = params.get("fallback_median", 0.0)
                pred_medians = params.get("pred_medians", {})
                pred_scales = params.get("pred_scales", {})
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        _it_num = pd.to_numeric(data[{repr(col)}], errors="coerce").astype(float)')
                lines.append('        _it_null = _it_num.isna()')
                lines.append('        if _it_null.any():')
                if feat_cols and len(coef) == len(feat_cols):
                    lines.append(f'            _it_cols = {repr(feat_cols)}')
                    lines.append('            if all(c in data.columns for c in _it_cols):')
                    lines.append(f'                _p_med = {repr(pred_medians)}')
                    lines.append(f'                _p_sc = {repr(pred_scales)}')
                    lines.append('                _Xq = np.column_stack([((pd.to_numeric(data.loc[_it_null, c], errors="coerce").fillna(float(_p_med.get(c, 0.0))).to_numpy(dtype=float) - float(_p_med.get(c, 0.0))) / (float(_p_sc.get(c, 1.0)) or 1.0)) for c in _it_cols])')
                    lines.append(f'                _it_num.loc[_it_null] = {float(intercept)!r} + _Xq @ np.asarray({repr(coef)}, dtype=float)')
                    lines.append('            else:')
                    lines.append(f'                _it_num = _it_num.fillna({repr(fallback)})')
                else:
                    lines.append(f'            _it_num = _it_num.fillna({repr(fallback)})')
                lines.append(f'        data[{repr(col)}] = _it_num')

            elif opt == "keep_first":
                lines.append('    if not is_test:')
                lines.append('        data = data.drop_duplicates(keep="first")')

            elif opt == "keep_last":
                lines.append('    if not is_test:')
                lines.append('        data = data.drop_duplicates(keep="last")')

            elif opt == "drop_all_conflicting":
                tgt = params.get("target_column")
                lines.append(f'    if not is_test and {repr(tgt)} in data.columns and len(data.columns) > 1:')
                lines.append(f'        feat_cols = [c for c in data.columns if c != {repr(tgt)}]')
                lines.append('        feat_dups = data[data.duplicated(subset=feat_cols, keep=False)]')
                lines.append('        if not feat_dups.empty:')
                lines.append(f'            nunique = feat_dups.groupby(feat_cols, dropna=False)[{repr(tgt)}].transform("nunique")')
                lines.append('            data = data.drop(index=feat_dups[nunique > 1].index)')

            elif opt == "normalize_and_drop":
                lines.append('    for c in data.columns:')
                lines.append('        if data[c].dtype == object or pd.api.types.is_string_dtype(data[c].dtype):')
                lines.append('            _mask = data[c].notna()')
                lines.append('            data.loc[_mask, c] = data.loc[_mask, c].astype(str).str.strip().str.lower()')
                lines.append('    if not is_test:')
                lines.append('        data = data.drop_duplicates(keep="first")')

            elif opt == "convert_to_numeric":
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append('        def _strip_symbols_fn(val):')
                lines.append('            if pd.isna(val): return np.nan')
                lines.append('            s = str(val).strip()')
                lines.append('            for sym in ["$", "€", "£", "¥", "₹", "%", ","]:')
                lines.append('                s = s.replace(sym, "")')
                lines.append('            for u in ["kg", "km", "cm", "mm", "lbs", "m", "g", "oz", "usd", "eur", "k"]:')
                lines.append('                s = re.sub(rf"\\s*{u}\\b", "", s, flags=re.IGNORECASE)')
                lines.append('            try: return float(s.strip())')
                lines.append('            except: return np.nan')
                lines.append(f'        data[{repr(col)}] = data[{repr(col)}].apply(_strip_symbols_fn).astype(float)')

            elif opt == "parse_date_day_first":
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(col)}] = pd.to_datetime(data[{repr(col)}], dayfirst=True, errors="coerce")')

            elif opt == "parse_date_month_first":
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(col)}] = pd.to_datetime(data[{repr(col)}], dayfirst=False, errors="coerce")')

            elif opt == "parse_date":
                dfirst = bool(params.get("dayfirst", False))
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(col)}] = pd.to_datetime(data[{repr(col)}], dayfirst={dfirst}, errors="coerce")')

            elif opt == "encode_boolean":
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append('        _bmap = {"yes": 1, "no": 0, "y": 1, "n": 0, "true": 1, "false": 0, "t": 1, "f": 0, "1": 1, "0": 0}')
                lines.append(f'        _nn = data[{repr(col)}].notna()')
                lines.append(f'        _mapped = pd.Series(np.nan, index=data.index, dtype=float)')
                lines.append(f'        _mapped.loc[_nn] = data.loc[_nn, {repr(col)}].astype(str).str.strip().str.lower().map(_bmap)')
                lines.append(f'        data[{repr(col)}] = _mapped.astype(int) if _mapped.notna().all() else _mapped.astype("Int64")')

            elif opt == "coerce_numeric":
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(col)}] = pd.to_numeric(data[{repr(col)}], errors="coerce")')

            elif opt == "set_to_null":
                min_b = params.get("min_bound")
                max_b = params.get("max_bound")
                inv_vals = params.get("invalid_values")
                lines.append(f'    if {repr(col)} in data.columns:')
                if col and (col.lower() == "age" or col.lower().endswith("_age")):
                    lines.append(f'        data.loc[(data[{repr(col)}] < 0) | (data[{repr(col)}] > 120), {repr(col)}] = np.nan')
                elif col and (any(t in col.lower() for t in ["pct", "percent", "discount_pct", "tax_rate", "interest_rate", "commission_rate", "error_rate", "conversion_rate", "churn_rate"]) or col.lower() == "rate"):
                    lines.append(f'        data.loc[(data[{repr(col)}] < 0) | (data[{repr(col)}] > 100), {repr(col)}] = np.nan')
                elif min_b is not None or max_b is not None:
                    if min_b is not None:
                        lines.append(f'        data.loc[data[{repr(col)}] < {repr(min_b)}, {repr(col)}] = np.nan')
                    if max_b is not None:
                        lines.append(f'        data.loc[data[{repr(col)}] > {repr(max_b)}, {repr(col)}] = np.nan')
                elif inv_vals:
                    lines.append(f'        data.loc[data[{repr(col)}].isin({repr(inv_vals)}), {repr(col)}] = np.nan')
                else:
                    lines.append(f'        data.loc[data[{repr(col)}] < 0, {repr(col)}] = np.nan')

            elif opt in ("clip_iqr", "clip_percentile"):
                lower = params.get("lower")
                upper = params.get("upper")
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(col)}] = data[{repr(col)}].clip(lower={lower}, upper={upper})')

            elif opt == "log_transform":
                shift = params.get("shift", 0.0)
                lines.append(f'    if {repr(col)} in data.columns:')
                lines.append(f'        data[{repr(col)}] = np.log1p(pd.to_numeric(data[{repr(col)}], errors="coerce") + {shift})')

            elif opt == "power_transform":
                lam = params.get("lambda_")
                sc_mean = params.get("scaler_mean", 0.0)
                sc_scale = params.get("scaler_scale", 1.0)
                if lam is not None:
                    lines.append(f'    if {repr(col)} in data.columns:')
                    lines.append(f'        _pt_num = pd.to_numeric(data[{repr(col)}], errors="coerce")')
                    lines.append('        _pt_mask = _pt_num.notna()')
                    lines.append('        if _pt_mask.any():')
                    lines.append('            _v = _pt_num.loc[_pt_mask].to_numpy(dtype=float)')
                    lines.append('            _out = np.empty_like(_v, dtype=float)')
                    lines.append('            _pos = _v >= 0')
                    lines.append(f'            _lam = {float(lam)!r}')
                    lines.append('            _out[_pos] = np.log1p(_v[_pos]) if abs(_lam) < 1e-12 else (np.power(_v[_pos] + 1.0, _lam) - 1.0) / _lam')
                    lines.append('            _out[~_pos] = -np.log1p(-_v[~_pos]) if abs(_lam - 2.0) < 1e-12 else -(np.power(1.0 - _v[~_pos], 2.0 - _lam) - 1.0) / (2.0 - _lam)')
                    lines.append(f'            _res = pd.Series(np.nan, index=data.index, dtype=float)')
                    lines.append(f'            _res.loc[_pt_mask] = (_out - {float(sc_mean)!r}) / {float(sc_scale if sc_scale > 1e-12 else 1.0)!r}')
                    lines.append(f'            data[{repr(col)}] = _res')

            elif opt == "random_oversample":
                lines.append('    if not is_test:')
                lines.append(f'        if {repr(col)} in data.columns:')
                lines.append(f'            max_c = data[{repr(col)}].value_counts().max()')
                lines.append(f'            dfs = [grp.sample(max_c, replace=True, random_state=42) for _, grp in data.groupby({repr(col)})]')
                lines.append('            data = pd.concat(dfs, ignore_index=True)')

            elif opt == "random_undersample":
                lines.append('    if not is_test:')
                lines.append(f'        if {repr(col)} in data.columns:')
                lines.append(f'            min_c = data[{repr(col)}].value_counts().min()')
                lines.append(f'            dfs = [grp.sample(min_c, replace=False, random_state=42) for _, grp in data.groupby({repr(col)})]')
                lines.append('            data = pd.concat(dfs, ignore_index=True)')

            elif opt == "class_weight":
                lines.append(f'    # Model-level: class_weight="balanced" applied to classifier when training on {repr(col)}')

            elif opt == "smote":
                lines.append('    if not is_test:')
                lines.append(f'        if {repr(col)} in data.columns:')
                lines.append('            from imblearn.over_sampling import SMOTE')
                lines.append(f'            _X = data.drop(columns=[{repr(col)}])')
                lines.append(f'            _y = data[{repr(col)}]')
                lines.append('            _k = min(5, max(1, int(_y.value_counts().min()) - 1))')
                lines.append('            _sm = SMOTE(k_neighbors=_k, random_state=42)')
                lines.append('            _X_res, _y_res = _sm.fit_resample(_X, _y)')
                lines.append('            data = pd.DataFrame(_X_res, columns=_X.columns)')
                lines.append(f'            data[{repr(col)}] = _y_res')

            elif opt in ("threshold_tuning", "leave", "keep_with_acknowledgement", "time_split", "group_split"):
                lines.append(f'    # Strategy "{opt}" on {repr(col)} preserves natural data distribution.')

            lines.append('')

        lines.extend([
            '    return data',
            '',
            'if __name__ == "__main__":',
            f'    raw_df = pd.read_csv({repr(raw_data_path)}, keep_default_na=False)',
            '    cleaned_df = clean_dataset(raw_df, is_test=False)',
            f'    print(f"Cleaned dataset shape: {{cleaned_df.shape}}")',
            '    cleaned_df.to_csv("cleaned_data.csv", index=False)',
        ])

        return "\n".join(lines)

    def export_reproduce_file(self, output_path: str, raw_data_path: str = "data.csv") -> Path:
        """Writes reproduce.py to disk."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        code = self.export_reproduce_code(raw_data_path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        return path


def fit_evaluation_remediation(train, held_out, target, decisions, *, split_column=None):
    """Fit decisions on one training partition and replay them on its holdout."""
    if split_column is not None:
        train = train.drop(columns=split_column)
        held_out = held_out.drop(columns=split_column)
    if not decisions:
        return train, held_out
    pipeline = RemediationPipeline()
    for decision in decisions:
        if split_column is not None and decision.column == split_column:
            continue
        if decision.column == target and not decision.issue_id.startswith("imbalance"):
            raise ValueError("Evaluation remediation cannot transform the target.")
        if decision.issue_id.startswith("null") and decision.option_id in {"knn", "iterative"}:
            decision = replace(decision, params={**decision.params, "target_column": target})
        if decision.issue_id.startswith("outlier") and decision.column == "__multivariate__":
            params = {key: value for key, value in decision.params.items() if key not in {"drop_indices", "row_indices"}}
            decision = replace(decision, params={**params, "target_column": target})
        pipeline.record_decision(decision, train)
    clean_train = pipeline.transform(train)
    clean_holdout = pipeline.transform(held_out, is_test=True)
    if target not in clean_holdout or not clean_holdout[target].equals(held_out[target]):
        raise ValueError("Evaluation remediation changed held-out targets.")
    return clean_train, clean_holdout


# Convenience alias for experiment manifests and standalone scripts
CleaningPipeline = RemediationPipeline
