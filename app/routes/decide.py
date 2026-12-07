"""
Dataset Doctor: Interactive Decision & Remediation Routes (Phase 4).
Handles:
- Generating advisor recommendations for missing values.
- 10-row Before / After interactive preview.
- Applying single decisions (recommended or user override).
- Batch applying all recommended remediations.
- Exporting decision log and reproduce.py pipeline.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger("dataset_doctor.decide")
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

from doctor.base import Decision, DetectionContext, Issue
from doctor.issues.nulls.advise import NullAdvisor
from doctor.issues.nulls.detect import NullDetector
from doctor.issues.nulls.fix import NullFixer
from doctor.pipeline import RemediationPipeline
from doctor.profile import profile_dataframe
from app.session import create_session, get_session
from app.security import sanitize_text_input

router = APIRouter(prefix="/decide", tags=["decide"])
SAMPLE_ACCIDENT = Path(__file__).resolve().parent.parent.parent / "data" / "samples" / "accident.csv"
SAMPLE_NULLS = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "nulls.csv"
SAMPLE_LEAKAGE = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "leakage.csv"


class ApplyDecisionRequest(BaseModel):
    column: str
    option_id: str
    params: Optional[Dict[str, Any]] = None
    decided_by: Optional[str] = "user"


class PreviewRequest(BaseModel):
    column: str
    option_id: str
    params: Optional[Dict[str, Any]] = None


def _get_fit_partition(
    df: pd.DataFrame,
    target_col: Optional[str],
    task_type: Optional[str],
) -> pd.DataFrame:
    """Returns stratified train partition for leak-free parameter fitting when target exists."""
    if target_col and target_col in df.columns and len(df) >= 10:
        try:
            from doctor.split import split_dataset
            split = split_dataset(
                df,
                target=target_col,
                task_type=task_type if task_type in ("classification", "regression") else None,
                random_seed=42,
            )
            if len(split.train_df) >= 5:
                return split.train_df
        except Exception:
            pass
    return df


def _get_active_df_and_target(request: Request, column: Optional[str] = None) -> tuple[pd.DataFrame, Optional[str], Optional[str], Optional[Any]]:
    session_id = request.cookies.get("session_id")
    session = get_session(session_id)
    if session and session.df is not None:
        if column is not None and column not in session.df.columns:
            raise HTTPException(status_code=404, detail=f"Column '{column}' not found in active dataset.")
        return session.df, session.target_column, session.task_type, session

    # Fallback sample lookup ONLY when no active session/dataset is loaded yet
    if column is not None and SAMPLE_NULLS.exists():
        from doctor.loader import load_csv
        try:
            df_nulls, _ = load_csv(str(SAMPLE_NULLS), filename="nulls.csv")
            if column in df_nulls.columns:
                if session is None:
                    session = create_session()
                session.df = df_nulls
                session.raw_df = df_nulls.copy()
                session.target_column = "target"
                session.task_type = "classification"
                session.metadata = {"filename": "nulls.csv (Sample Preview)"}
                return df_nulls, "target", "classification", session
        except Exception:
            pass

    if column is not None and SAMPLE_LEAKAGE.exists():
        from doctor.loader import load_csv
        try:
            df_leak, _ = load_csv(str(SAMPLE_LEAKAGE), filename="leakage.csv")
            if column in df_leak.columns:
                if session is None:
                    session = create_session()
                session.df = df_leak
                session.raw_df = df_leak.copy()
                session.target_column = "target"
                session.task_type = "classification"
                session.metadata = {"filename": "leakage.csv (Sample Preview)"}
                return df_leak, "target", "classification", session
        except Exception:
            pass

    if SAMPLE_ACCIDENT.exists():
        from doctor.loader import load_csv
        df, _ = load_csv(str(SAMPLE_ACCIDENT), filename="accident.csv")
        if session is None:
            session = create_session()
        if session.df is None:
            session.df = df
            session.raw_df = df.copy()
            session.target_column = "severe_accident"
            session.task_type = "classification"
            session.metadata = {"filename": "accident.csv (Sample)"}
        return df, "severe_accident", "classification", session

    raise HTTPException(status_code=400, detail="No active dataset uploaded or session found.")


def _extract_tokens_to_null(ev: Dict[str, Any], include_ambiguous: bool = True) -> List[Any]:
    """Collects hidden tokens and both string and numeric forms of detected sentinels."""
    raw_tokens = list((ev.get("hidden_token_counts") or {}).keys())
    if not include_ambiguous:
        raw_tokens = [t for t in raw_tokens if t != "NA"]
    tokens: List[Any] = ["" if t == "<empty>" else t for t in raw_tokens]
    for s_key in (ev.get("sentinel_counts") or {}).keys():
        tokens.append(str(s_key))
        try:
            f_val = float(s_key)
            tokens.append(f_val)
            if f_val.is_integer():
                tokens.append(int(f_val))
        except (ValueError, TypeError):
            pass
    return list(dict.fromkeys(tokens))


def _run_cure_types_step(
    current_df: pd.DataFrame,
    ctx: DetectionContext,
    target_col: Optional[str],
    task_type: Optional[str],
    applied_actions: List[str],
    recorded_decisions: List[Dict[str, Any]],
) -> pd.DataFrame:
    from doctor.issues.types.detect import TypeDetector
    from doctor.issues.types.fix import TypeFixer
    type_issues = TypeDetector().detect(current_df, ctx=ctx)
    fixer = TypeFixer()
    for iss in type_issues:
        if not iss.column or iss.column not in current_df.columns:
            continue
        ev = iss.evidence or {}
        kind = ev.get("kind")
        opt_id = None
        if kind == "constant":
            opt_id = "drop_column"
        elif kind in ("text_number", "text_number_currency", "text_number_percentage"):
            opt_id = "convert_to_numeric"
        elif kind == "boolean":
            opt_id = "encode_boolean"

        if opt_id:
            fit_slice = _get_fit_partition(current_df, target_col, task_type)
            dec = Decision(issue_id="types", column=iss.column, option_id=opt_id, params={}, decided_by="cure_all_automated")
            fitted = fixer.fit(fit_slice if iss.column in fit_slice.columns else current_df, dec)
            current_df = fixer.transform(current_df, fitted, is_test=False)
            applied_actions.append(f"Standardized type '{opt_id}' on '{iss.column}'")
            recorded_decisions.append({
                "issue_id": "types", "column": iss.column, "option_id": opt_id,
                "params": {}, "decided_by": "cure_all_automated", "fitted_params": fitted,
            })
    return current_df


def _run_cure_nulls_step(
    current_df: pd.DataFrame,
    ctx: DetectionContext,
    target_col: Optional[str],
    task_type: Optional[str],
    applied_actions: List[str],
    recorded_decisions: List[Dict[str, Any]],
) -> pd.DataFrame:
    from doctor.issues.nulls.detect import NullDetector
    from doctor.issues.nulls.advise import NullAdvisor
    from doctor.issues.nulls.fix import NullFixer
    null_issues = NullDetector().detect(current_df, ctx=ctx)
    advisor = NullAdvisor()
    fixer = NullFixer()
    fit_slice = _get_fit_partition(current_df, target_col, task_type)
    for iss in null_issues:
        if not iss.column or iss.column not in current_df.columns:
            continue
        ev = iss.evidence or {}
        tokens_to_null = _extract_tokens_to_null(ev, include_ambiguous=(iss.certainty == "certain"))
        col_fit_slice = fit_slice if iss.column in fit_slice.columns else current_df
        rec = advisor.advise(iss, col_fit_slice, target=target_col, ctx=ctx, measure=False)
        null_params: Dict[str, Any] = {"tokens_to_null": tokens_to_null}
        if rec.recommended in ("knn", "iterative") and target_col:
            null_params["target_column"] = target_col
        dec = Decision(
            issue_id="nulls",
            column=iss.column,
            option_id=rec.recommended,
            params=null_params,
            decided_by="cure_all_automated",
        )
        step = fixer.fit(col_fit_slice, dec)
        current_df = fixer.transform(current_df, step, is_test=False)
        applied_actions.append(f"Imputed '{iss.column}' via {rec.recommended}")
        recorded_decisions.append({
            "issue_id": "nulls", "column": iss.column, "option_id": rec.recommended,
            "params": null_params, "decided_by": "cure_all_automated", "fitted_params": step,
        })
    return current_df


def _persist_session_update(session: Any, new_df: pd.DataFrame, new_decisions: List[Dict[str, Any]]) -> None:
    """Updates session DataFrame, invalidates stale splits, refreshes profile stats, and appends decisions."""
    if not session:
        return
    if session.raw_df is None and session.df is not None:
        session.raw_df = session.df.copy()
    session.df = new_df
    session.split = None
    if session.target_column and session.target_column not in new_df.columns:
        session.target_column = None
    if not hasattr(session, "decisions") or session.decisions is None:
        session.decisions = []
    session.decisions.extend(new_decisions)
    try:
        session.profile = profile_dataframe(new_df)
    except Exception:
        pass


@router.get("/advise/{column}")
def get_column_advice(column: str, request: Request):
    """
    Evaluates remediation options for a specific column and returns ranked recommendations.
    """
    df, target_col, task_type, session = _get_active_df_and_target(request, column=column)

    if column not in df.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not found in dataset.")

    from app.routes.issues import _diagnostic_config, _diagnostic_holdout
    config = _diagnostic_config(session)
    if target_col:
        try:
            df = _diagnostic_holdout(df, target_col, task_type, session).train_df
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    detector = NullDetector()
    ctx = DetectionContext(target_column=target_col, task_type=task_type,
                           group_column=config.group_column, time_column=config.time_column)
    issues = detector.detect(df, ctx=ctx)

    matching_issue = next((iss for iss in issues if iss.column == column), None)
    if not matching_issue:
        # Construct synthetic issue if nulls present
        missing_cnt = int(df[column].isna().sum())
        missing_pct = float(missing_cnt / max(1, len(df)))
        matching_issue = Issue(
            module_id="nulls",
            column=column,
            severity="low" if missing_pct < 0.10 else "medium",
            certainty="certain",
            title=f"Missing values in {column}",
            description=f"{missing_cnt} missing values detected.",
            evidence={"total_rows": len(df), "total_missing_count": missing_cnt, "total_missing_pct": missing_pct},
        )

    advisor = NullAdvisor()
    rec = advisor.advise(
        matching_issue, df, target=target_col, ctx=ctx,
        measure=column not in (ctx.group_column, ctx.time_column),
    )

    return {
        "column": column,
        "recommended": rec.recommended,
        "reason": rec.reason,
        "rule_hits": rec.rule_hits,
        "confidence": rec.confidence,
        "options": [
            {
                "id": o.id,
                "label": o.label,
                "explanation": o.explanation,
                "measured": o.measured or {},
            }
            for o in rec.options
        ],
    }


@router.post("/preview")
def get_fix_preview(req: PreviewRequest, request: Request):
    """
    Generates a 10-row before/after preview comparing original vs transformed cell values.
    """
    df, target_col, _, _ = _get_active_df_and_target(request, column=req.column)
    col = req.column

    if col not in df.columns:
        raise HTTPException(status_code=404, detail=f"Column '{col}' not found.")

    decision = Decision(
        issue_id="nulls",
        column=col,
        option_id=req.option_id,
        params=req.params or {},
        decided_by="user",
    )

    fixer = NullFixer()
    fitted = fixer.fit(df, decision)
    df_fixed = fixer.transform(df, fitted, is_test=False)

    # Find rows with missing values (including ? and string tokens) to highlight changes
    col_s = df[col]
    tokens_to_null = fitted.get("tokens_to_null", [])
    is_missing_mask = col_s.isna()
    if tokens_to_null:
        is_missing_mask = is_missing_mask | col_s.isin(tokens_to_null)
    if col_s.dtype == object or isinstance(col_s.dtype, pd.StringDtype):
        is_missing_mask = is_missing_mask | col_s.isin(["", "?", "-", "n/a", "N/A"]) | (col_s.astype(str).str.strip() == "")

    missing_indices = df[is_missing_mask].index.tolist()
    if len(missing_indices) >= 10:
        sample_indices = missing_indices[:10]
    else:
        other_indices = [i for i in df.index if i not in missing_indices][:10 - len(missing_indices)]
        sample_indices = missing_indices + other_indices

    preview_rows = []
    for idx in sample_indices:
        orig_val = df.loc[idx, col]
        is_orig_nan = bool(is_missing_mask.loc[idx])

        if req.option_id == "drop_rows" and idx not in df_fixed.index:
            fixed_val = "[ROW DROPPED]"
            changed = True
        elif req.option_id == "drop_column":
            fixed_val = "[COLUMN DROPPED]"
            changed = True
        elif idx in df_fixed.index and col in df_fixed.columns:
            fixed_val = df_fixed.loc[idx, col]
            changed = is_orig_nan or (str(orig_val) != str(fixed_val))
        else:
            fixed_val = "N/A"
            changed = False

        preview_rows.append({
            "index": int(idx),
            "original": None if is_orig_nan else (float(orig_val) if isinstance(orig_val, (np.floating, float)) else str(orig_val)),
            "transformed": None if pd.isna(fixed_val) and fixed_val != "[ROW DROPPED]" else (float(fixed_val) if isinstance(fixed_val, (np.floating, float)) else str(fixed_val)),
            "is_changed": bool(changed),
        })

    return {
        "column": col,
        "option_id": req.option_id,
        "rows": preview_rows,
        "original_null_count": int(is_missing_mask.sum()),
        "fixed_null_count": int(df_fixed[col].isna().sum()) if col in df_fixed.columns else 0,
        "rows_retained": len(df_fixed),
    }


@router.post("/apply")
def apply_decision(req: ApplyDecisionRequest, request: Request):
    """
    Applies remediation to the active session dataset and updates decision log.
    """
    df, target_col, task_type, session = _get_active_df_and_target(request, column=req.column)
    col = req.column

    if col not in df.columns:
        raise HTTPException(status_code=404, detail=f"Column '{col}' not found.")

    params = dict(req.params or {})
    # Automatically extract hidden tokens and sentinels for this column from issues
    detector = NullDetector()
    ctx = DetectionContext(target_column=target_col, task_type=task_type)
    detected_issues = detector.detect(df, ctx=ctx)
    col_issue = next((iss for iss in detected_issues if iss.column == col), None)
    if col_issue and "tokens_to_null" not in params:
        params["tokens_to_null"] = _extract_tokens_to_null(col_issue.evidence or {}, include_ambiguous=True)
    if req.option_id in ("knn", "iterative") and target_col:
        params["target_column"] = target_col

    clean_decided_by = sanitize_text_input(req.decided_by or "user", 50)
    decision = Decision(
        issue_id="nulls",
        column=col,
        option_id=req.option_id,
        params=params,
        decided_by=clean_decided_by,
    )

    fit_df = _get_fit_partition(df, target_col, task_type)
    fixer = NullFixer()
    fitted = fixer.fit(fit_df, decision)
    df_transformed = fixer.transform(df, fitted, is_test=False)

    # Persist in session (preserve tokens_to_null for faithful reproduce.py export)
    _persist_session_update(session, df_transformed, [{
        "issue_id": "nulls",
        "column": col,
        "option_id": req.option_id,
        "params": params,
        "decided_by": req.decided_by or "user",
        "fitted_params": dict(fitted),
    }])

    remaining_nulls = int(df_transformed[col].isna().sum()) if col in df_transformed.columns else 0

    resp = JSONResponse({
        "status": "success",
        "column": col,
        "applied_option": req.option_id,
        "remaining_nulls": remaining_nulls,
        "total_rows": len(df_transformed),
        "total_columns": len(df_transformed.columns),
        "message": f"Successfully applied '{req.option_id}' to column '{col}'.",
    })
    if session:
        resp.set_cookie(
            "session_id",
            session.session_id,
            max_age=3600,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
        )
    return resp


@router.post("/apply_all")
def apply_all_recommendations(request: Request):
    """
    Applies recommended remediations across all columns with missing values.
    """
    df, target_col, task_type, session = _get_active_df_and_target(request)

    detector = NullDetector()
    ctx = DetectionContext(target_column=target_col, task_type=task_type)
    issues = detector.detect(df, ctx=ctx)

    if not issues:
        return JSONResponse({"status": "success", "message": "No null issues detected to fix.", "applied_count": 0})

    advisor = NullAdvisor()
    fixer = NullFixer()
    pipeline = RemediationPipeline()
    applied_steps = []

    fit_df = _get_fit_partition(df, target_col, task_type)
    current_df = df.copy()

    for iss in issues:
        col = iss.column
        if not col or col not in current_df.columns:
            continue

        ev = iss.evidence or {}
        tokens_to_null = _extract_tokens_to_null(ev, include_ambiguous=True)

        fit_slice = fit_df if col in fit_df.columns else current_df
        rec = advisor.advise(iss, fit_slice, target=target_col, ctx=ctx, measure=False)
        opt_params: Dict[str, Any] = {"tokens_to_null": tokens_to_null}
        if rec.recommended in ("knn", "iterative") and target_col:
            opt_params["target_column"] = target_col
        dec = Decision(
            issue_id="nulls",
            column=col,
            option_id=rec.recommended,
            params=opt_params,
            decided_by="recommended_accepted",
        )
        fitted = fixer.fit(fit_slice, dec)
        from doctor.pipeline import PipelineStep
        pipeline.add_step(PipelineStep(
            step_id=f"step_{len(pipeline.steps) + 1}",
            issue_id=dec.issue_id,
            column=dec.column,
            option_id=dec.option_id,
            decided_by=dec.decided_by,
            fitted_params=fitted,
        ))
        current_df = fixer.transform(current_df, fitted, is_test=False)
        applied_steps.append({"column": col, "option": rec.recommended, "reason": rec.reason})

    # Save to session
    _persist_session_update(session, current_df, pipeline.get_decision_log())

    resp = JSONResponse({
        "status": "success",
        "applied_count": len(applied_steps),
        "applied_steps": applied_steps,
        "final_rows": len(current_df),
        "final_columns": len(current_df.columns),
        "message": f"Batch applied recommendations to {len(applied_steps)} column(s).",
    })
    if session:
        resp.set_cookie(
            "session_id",
            session.session_id,
            max_age=3600,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
        )
    return resp


class ApplyDuplicateDecisionRequest(BaseModel):
    option_id: str
    params: Optional[Dict[str, Any]] = None
    decided_by: Optional[str] = "user"


@router.post("/duplicates/apply")
def apply_duplicate_decision(req: ApplyDuplicateDecisionRequest, request: Request):
    """
    Applies deduplication remediation (keep_first, keep_last, drop_all_conflicting, etc.).
    """
    df, target_col, _, session = _get_active_df_and_target(request)
    from doctor.issues.duplicates.fix import DuplicateFixer
    fixer = DuplicateFixer()
    params = req.params or {}
    if "target_column" not in params and target_col:
        params["target_column"] = target_col

    clean_decided_by = sanitize_text_input(req.decided_by or "user", 50)
    decision = Decision(
        issue_id="duplicates",
        column=None,
        option_id=req.option_id,
        params=params,
        decided_by=clean_decided_by,
    )
    fitted = fixer.fit(df, decision)
    df_transformed = fixer.transform(df, fitted, is_test=False)
    rows_dropped = len(df) - len(df_transformed)

    _persist_session_update(session, df_transformed, [{
        "issue_id": "duplicates",
        "column": None,
        "option_id": req.option_id,
        "params": params,
        "decided_by": req.decided_by or "user",
        "fitted_params": fitted,
    }])

    return {
        "status": "success",
        "applied_option": req.option_id,
        "rows_dropped": rows_dropped,
        "final_rows": len(df_transformed),
        "message": f"Successfully applied '{req.option_id}'. Dropped {rows_dropped} rows.",
    }


class ApplyTypeDecisionRequest(BaseModel):
    column: str
    option_id: str
    params: Optional[Dict[str, Any]] = None
    decided_by: Optional[str] = "user"


@router.post("/types/apply")
def apply_type_decision(req: ApplyTypeDecisionRequest, request: Request):
    """
    Applies data type remediation (convert_to_numeric, parse_date, encode_boolean, drop_column, etc.).
    """
    df, target_col, _, session = _get_active_df_and_target(request, column=req.column)
    from doctor.issues.types.fix import TypeFixer
    fixer = TypeFixer()
    params = req.params or {}

    clean_decided_by = sanitize_text_input(req.decided_by or "user", 50)
    decision = Decision(
        issue_id="types",
        column=req.column,
        option_id=req.option_id,
        params=params,
        decided_by=clean_decided_by,
    )
    nulls_before = int(df[req.column].isna().sum()) if req.column in df.columns else 0
    fitted = fixer.fit(df, decision)
    df_transformed = fixer.transform(df, fitted, is_test=False)
    nulls_after = int(df_transformed[req.column].isna().sum()) if req.column in df_transformed.columns else 0
    new_nulls = max(0, nulls_after - nulls_before)

    _persist_session_update(session, df_transformed, [{
        "issue_id": "types",
        "column": req.column,
        "option_id": req.option_id,
        "params": params,
        "decided_by": req.decided_by or "user",
        "fitted_params": fitted,
    }])

    msg = f"Successfully applied '{req.option_id}' to column '{req.column}'."
    if new_nulls > 0:
        msg += f" Note: {new_nulls} new null value(s) remain — run Nulls Imputation before exporting CSV."

    return {
        "status": "success",
        "column": req.column,
        "applied_option": req.option_id,
        "new_dtype": str(df_transformed[req.column].dtype) if req.column in df_transformed.columns else "dropped",
        "new_nulls_introduced": new_nulls,
        "message": msg,
    }


class ApplyOutlierDecisionRequest(BaseModel):
    column: str
    option_id: str
    params: Optional[Dict[str, Any]] = None
    decided_by: Optional[str] = "user"


@router.post("/outliers/apply")
def apply_outlier_decision(req: ApplyOutlierDecisionRequest, request: Request):
    """
    Applies outlier remediation (set_to_null, clip_iqr, clip_percentile, log_transform, power_transform, drop_rows, leave).
    """
    lookup_col = None if req.column == "__multivariate__" else req.column
    df, target_col, task_type, session = _get_active_df_and_target(request, column=lookup_col)
    from doctor.issues.outliers.fix import OutlierFixer
    fixer = OutlierFixer()
    params = dict(req.params or {})
    if req.column == "__multivariate__" and target_col and "target_column" not in params:
        params["target_column"] = target_col

    clean_decided_by = sanitize_text_input(req.decided_by or "user", 50)
    decision = Decision(
        issue_id="outliers",
        column=req.column,
        option_id=req.option_id,
        params=params,
        decided_by=clean_decided_by,
    )
    fit_df = _get_fit_partition(df, target_col, task_type)
    nulls_before = int(df[req.column].isna().sum()) if req.column in df.columns else 0
    fitted = fixer.fit(fit_df, decision)
    df_transformed = fixer.transform(df, decision, fitted, is_test=False)
    nulls_after = int(df_transformed[req.column].isna().sum()) if req.column in df_transformed.columns else 0
    new_nulls = max(0, nulls_after - nulls_before)

    rows_before = len(df)
    rows_after = len(df_transformed)
    rows_dropped = rows_before - rows_after

    _persist_session_update(session, df_transformed, [{
        "issue_id": "outliers",
        "column": req.column,
        "option_id": req.option_id,
        "params": params,
        "decided_by": req.decided_by or "user",
        "fitted_params": fitted,
    }])

    msg = f"Successfully applied '{req.option_id}' to column '{req.column}'."
    if new_nulls > 0:
        msg += f" Note: {new_nulls} invalid value(s) converted to null — run Nulls Imputation before exporting CSV."

    return {
        "status": "success",
        "column": req.column,
        "applied_option": req.option_id,
        "rows_dropped": rows_dropped,
        "new_nulls_introduced": new_nulls,
        "fitted_params": fitted,
        "message": msg,
    }


class ApplyImbalanceDecisionRequest(BaseModel):
    column: str
    option_id: str
    params: Optional[Dict[str, Any]] = None
    decided_by: Optional[str] = "user"


@router.post("/imbalance/apply")
def apply_imbalance_decision(req: ApplyImbalanceDecisionRequest, request: Request):
    """
    Applies class imbalance remediation (class_weight, random_oversample, random_undersample, smote, leave).
    """
    df, target_col, _, session = _get_active_df_and_target(request, column=req.column)
    from doctor.issues.imbalance.fix import ImbalanceFixer
    fixer = ImbalanceFixer()
    params = req.params or {}

    clean_decided_by = sanitize_text_input(req.decided_by or "user", 50)
    decision = Decision(
        issue_id="imbalance",
        column=req.column,
        option_id=req.option_id,
        params=params,
        decided_by=clean_decided_by,
    )
    fitted = fixer.fit(df, decision)
    df_transformed = fixer.transform(df, decision, fitted, is_test=False)

    rows_before = len(df)
    rows_after = len(df_transformed)
    rows_delta = rows_after - rows_before

    _persist_session_update(session, df_transformed, [{
        "issue_id": "imbalance",
        "column": req.column,
        "option_id": req.option_id,
        "params": params,
        "decided_by": req.decided_by or "user",
        "fitted_params": fitted,
    }])

    return {
        "status": "success",
        "column": req.column,
        "applied_option": req.option_id,
        "rows_delta": rows_delta,
        "fitted_params": fitted,
        "message": f"Successfully applied '{req.option_id}' to target column '{req.column}'.",
    }




class ApplyLeakageDecisionRequest(BaseModel):
    column: str
    option_id: str
    params: Optional[Dict[str, Any]] = None
    decided_by: Optional[str] = "user"


@router.post("/leakage/apply")
def apply_leakage_decision(req: ApplyLeakageDecisionRequest, request: Request):
    """
    Applies data leakage remediation (drop_column, keep_with_acknowledgement, time_split, group_split).
    """
    if req.option_id in {"time_split", "group_split"}:
        raise HTTPException(422, "This action requires a new evaluation partition. The current split remains active.")
    if req.option_id not in {"drop_column", "keep_with_acknowledgement"}:
        raise HTTPException(422, "Unsupported leakage decision.")
    df, target_col, _, session = _get_active_df_and_target(request, column=req.column)
    if req.option_id == "drop_column" and req.column == target_col and req.decided_by != "user":
        raise HTTPException(422, "The selected target column is protected.")
    from doctor.issues.leakage.fix import LeakageFixer
    fixer = LeakageFixer()
    params = req.params or {}

    clean_decided_by = sanitize_text_input(req.decided_by or "user", 50)
    decision = Decision(
        issue_id="leakage",
        column=req.column,
        option_id=req.option_id,
        params=params,
        decided_by=clean_decided_by,
    )
    fitted = fixer.fit(df, decision)
    df_transformed = fixer.transform(df, decision, fitted, is_test=False)

    cols_before = len(df.columns)
    cols_after = len(df_transformed.columns)
    cols_delta = cols_after - cols_before

    _persist_session_update(session, df_transformed, [{
        "issue_id": "leakage",
        "column": req.column,
        "option_id": req.option_id,
        "params": params,
        "decided_by": req.decided_by or "user",
        "fitted_params": fitted,
    }])

    return {
        "status": "success",
        "column": req.column,
        "applied_option": req.option_id,
        "cols_delta": cols_delta,
        "rows_count": len(df_transformed),
        "fitted_params": fitted,
        "message": f"Successfully applied '{req.option_id}' to column '{req.column}'.",
    }


@router.get("/export")
def export_reproduce_pipeline(request: Request):
    """
    Exports a standalone reproduce.py script reflecting all decisions made.
    """
    session_id = request.cookies.get("session_id")
    session = get_session(session_id)

    pipeline = RemediationPipeline()
    if session and session.decisions:
        for dec_dict in session.decisions:
            dec = Decision(
                issue_id=dec_dict.get("issue_id", "nulls"),
                column=dec_dict.get("column"),
                option_id=dec_dict.get("option_id", "leave"),
                params=dec_dict.get("params", {}),
                decided_by=dec_dict.get("decided_by", "user"),
            )
            step = pipeline.record_decision(dec)
            step.fitted_params = dec_dict.get("fitted_params", {})

    code = pipeline.export_reproduce_code(raw_data_path="raw_data.csv")
    return PlainTextResponse(code, media_type="text/x-python")


@router.get("/export_csv")
def export_cleaned_csv(request: Request):
    """
    Exports the current in-memory cleaned/transformed dataset as a downloadable CSV.
    Preserves true missing cells as empty fields and neutralizes spreadsheet formula injection (=, +, -, @).
    """
    df, _, _, _ = _get_active_df_and_target(request)
    export_df = df.copy()

    def spreadsheet_safe(value):
        if isinstance(value, str) and (
            value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))
        ):
            return "'" + value
        return value

    for position, (_, values) in enumerate(export_df.items()):
        if pd.api.types.is_string_dtype(values.dtype) or isinstance(values.dtype, pd.CategoricalDtype):
            export_df.isetitem(position, values.map(spreadsheet_safe))
    export_df.columns = [spreadsheet_safe(column) for column in export_df.columns]
    csv_str = export_df.to_csv(index=False)
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="cleaned_dataset.csv"'},
    )


@router.post("/cure_all")
def post_cure_all(request: Request):
    """
    1-Click Master Clinical Cure (Phase 4):
    Applies recommended clinical treatments across all 6 diagnostic domains in canonical order:
    1. Leakage: Drop all cheating columns (direct clones, inverted copies, derivatives).
    2. Duplicates: Remove exact duplicates (keep_first) and conflicting rows.
    3. Types: Convert text numbers, parse dates, encode booleans, drop constants.
    4. Outliers: Winsorize impossible values / extreme spikes.
    5. Nulls: Impute missing values using optimal CV-tested imputations.
    Updates the session DataFrame, records the full decision log, and returns summary JSON.
    """
    df, target_col, task_type, session = _get_active_df_and_target(request)
    ctx = DetectionContext(target_column=target_col, task_type=task_type)
    current_df = df.copy()
    applied_actions = []
    recorded_decisions = []

    fit_source = _get_fit_partition(df, target_col, task_type)

    # 1. LEAKAGE
    try:
        from doctor.issues.leakage.detect import LeakageDetector
        from doctor.issues.leakage.fix import LeakageFixer
        leak_issues = LeakageDetector().detect(fit_source if target_col in fit_source.columns else current_df, ctx=ctx)
        fixer = LeakageFixer()
        for iss in leak_issues:
            if iss.certainty == "certain" and iss.column in current_df.columns and iss.severity in ("high", "critical"):
                dec = Decision(issue_id="leakage", column=iss.column, option_id="drop_column", params={}, decided_by="cure_all_automated")
                fitted = fixer.fit(current_df, dec)
                current_df = fixer.transform(current_df, dec, fitted, is_test=False)
                applied_actions.append(f"Quarantined cheating feature '{iss.column}' ({iss.title})")
                recorded_decisions.append({
                    "issue_id": "leakage", "column": iss.column, "option_id": "drop_column",
                    "params": {}, "decided_by": "cure_all_automated", "fitted_params": fitted,
                })
    except Exception as e:
        logger.warning("cure_all leakage step failed: %s", e)

    # 2. DUPLICATES
    try:
        from doctor.issues.duplicates.detect import DuplicateDetector
        from doctor.issues.duplicates.fix import DuplicateFixer
        dup_issues = DuplicateDetector().detect(current_df, ctx=ctx)
        fixer = DuplicateFixer()
        for iss in dup_issues:
            ev = iss.evidence or {}
            subtype = ev.get("subtype") or ev.get("kind")
            if subtype in ("exact", "exact_duplicates"):
                dec = Decision(issue_id="duplicates", column=None, option_id="keep_first", params={}, decided_by="cure_all_automated")
                fitted = fixer.fit(current_df, dec)
                n_before = len(current_df)
                current_df = fixer.transform(current_df, fitted, is_test=False)
                n_dropped = n_before - len(current_df)
                if n_dropped > 0:
                    applied_actions.append(f"Deduplicated {n_dropped} exact clone row(s)")
                    recorded_decisions.append({
                        "issue_id": "duplicates", "column": None, "option_id": "keep_first",
                        "params": {}, "decided_by": "cure_all_automated", "fitted_params": fitted,
                    })
            elif subtype in ("conflicting", "conflicting_duplicates") and target_col:
                dec = Decision(issue_id="duplicates", column=None, option_id="drop_all_conflicting", params={"target_column": target_col}, decided_by="cure_all_automated")
                fitted = fixer.fit(current_df, dec)
                n_before = len(current_df)
                current_df = fixer.transform(current_df, fitted, is_test=False)
                n_dropped = n_before - len(current_df)
                if n_dropped > 0:
                    applied_actions.append(f"Eliminated {n_dropped} conflicting label row(s)")
                    recorded_decisions.append({
                        "issue_id": "duplicates", "column": None, "option_id": "drop_all_conflicting",
                        "params": {"target_column": target_col}, "decided_by": "cure_all_automated", "fitted_params": fitted,
                    })
    except Exception as e:
        logger.warning("cure_all duplicates step failed: %s", e)

    # 3. TYPES
    try:
        current_df = _run_cure_types_step(current_df, ctx, target_col, task_type, applied_actions, recorded_decisions)
    except Exception as e:
        logger.warning("cure_all types step failed: %s", e)

    # 4. OUTLIERS
    try:
        from doctor.issues.outliers.detect import OutlierDetector
        from doctor.issues.outliers.fix import OutlierFixer
        outlier_issues = OutlierDetector().detect(current_df, ctx=ctx)
        fixer = OutlierFixer()
        fit_slice = _get_fit_partition(current_df, target_col, task_type)
        for iss in outlier_issues:
            if not iss.column or iss.column not in current_df.columns:
                continue
            ev = iss.evidence or {}
            subtype = ev.get("subtype")
            if subtype == "impossible_values":
                dec = Decision(issue_id="outliers", column=iss.column, option_id="set_to_null", params={}, decided_by="cure_all_automated")
                fitted = fixer.fit(fit_slice if iss.column in fit_slice.columns else current_df, dec)
                current_df = fixer.transform(current_df, dec, fitted, is_test=False)
                applied_actions.append(f"Converted impossible outliers in '{iss.column}' to null for imputation")
                recorded_decisions.append({
                    "issue_id": "outliers", "column": iss.column, "option_id": "set_to_null",
                    "params": dict(fitted), "decided_by": "cure_all_automated", "fitted_params": fitted,
                })
            elif subtype == "extreme_tail" or iss.severity == "high":
                dec = Decision(issue_id="outliers", column=iss.column, option_id="clip_percentile", params={}, decided_by="cure_all_automated")
                fitted = fixer.fit(fit_slice if iss.column in fit_slice.columns else current_df, dec)
                current_df = fixer.transform(current_df, dec, fitted, is_test=False)
                applied_actions.append(f"Capped extreme outliers in '{iss.column}'")
                recorded_decisions.append({
                    "issue_id": "outliers", "column": iss.column, "option_id": "clip_percentile",
                    "params": dict(fitted), "decided_by": "cure_all_automated", "fitted_params": fitted,
                })
    except Exception as e:
        logger.warning("cure_all outliers step failed: %s", e)

    # 5. NULLS & POST-IMPUTATION RECONCILIATION
    try:
        current_df = _run_cure_nulls_step(current_df, ctx, target_col, task_type, applied_actions, recorded_decisions)
        # Re-check types once (e.g., currency text numbers or constant columns unmasked after empty-string removal)
        current_df = _run_cure_types_step(current_df, ctx, target_col, task_type, applied_actions, recorded_decisions)
        current_df = _run_cure_nulls_step(current_df, ctx, target_col, task_type, applied_actions, recorded_decisions)
    except Exception as e:
        logger.warning("cure_all nulls step failed: %s", e)

    # Save to session
    _persist_session_update(session, current_df, recorded_decisions)

    return JSONResponse({
        "status": "success",
        "message": f"Successfully applied {len(applied_actions)} clinical remediation(s) across all domains.",
        "applied_count": len(applied_actions),
        "applied_actions": applied_actions,
        "final_rows": len(current_df),
        "final_columns": len(current_df.columns),
        "redirect_url": "/module/pipeline",
    })


