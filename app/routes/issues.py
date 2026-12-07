"""
Diagnostic module routes for Dataset Doctor.
Renders individual issue module status, detection results, and advisor cards.
"""
import logging
from pathlib import Path
from typing import Literal
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, SecretStr

logger = logging.getLogger("dataset_doctor.issues")

from doctor.registry import get_all_modules, get_module
from doctor.base import DetectionContext
from doctor.issues.nulls.detect import NullDetector
from doctor.issues.nulls.explain import format_evidence_badge
from doctor.loader import load_csv
from doctor.eli5 import get_eli5_guide
from app.session import get_session

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))
SAMPLE_ACCIDENT = Path(__file__).resolve().parent.parent.parent / "data" / "samples" / "accident.csv"
SAMPLE_NULLS = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "nulls.csv"
SAMPLE_DUPLICATES = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "duplicates.csv"
SAMPLE_TYPES = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "types.csv"
SAMPLE_OUTLIERS = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "outliers.csv"
SAMPLE_IMBALANCE = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "imbalance.csv"
SAMPLE_LEAKAGE = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "leakage.csv"
SAMPLE_PIPELINE = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "pipeline.csv"
SAMPLE_EXPLAINABILITY = Path(__file__).resolve().parent.parent.parent / "data" / "planted" / "explainability.csv"


def _diagnostic_config(session):
    from doctor.split import SplitConfig
    mode = session.split_mode if session else "random"
    return SplitConfig(
        group_column=session.split_column if mode == "group" else None,
        time_column=session.split_column if mode == "time" else None,
    )


def _diagnostic_holdout(df, target, task_type, session):
    from doctor.split import split_dataset

    source = session.raw_df if session and session.raw_df is not None else df
    return split_dataset(
        source, target, task_type=task_type, config=_diagnostic_config(session),
    )


def _evaluation_decisions(session, target):
    from doctor.base import Decision

    return [
        Decision(
            item["issue_id"], item.get("column"), item["option_id"],
            item.get("params") or {}, item["decided_by"],
        )
        for item in (session.decisions if session else ())
        if item.get("column") != target or item["issue_id"].startswith("imbalance")
    ]


@router.get("/module/{module_id}", response_class=HTMLResponse)
def get_module_page(module_id: str, request: Request):
    module = get_module(module_id)
    if not module:
        raise HTTPException(status_code=404, detail=f"Module '{module_id}' not found.")

    session_id = request.cookies.get("session_id")
    session = get_session(session_id)
    active_filename = session.metadata.get("filename") if session and session.metadata else None

    df = None
    target_col = None
    task_type = None

    if session and session.df is not None:
        df = session.df
        target_col = session.target_column
        task_type = session.task_type
    elif module_id in ("nulls", "nulls_advisor") and SAMPLE_NULLS.exists():
        # Fallback to nulls planted dataset to show actual missing value diagnostics and advice
        try:
            df, _ = load_csv(str(SAMPLE_NULLS), filename="nulls.csv (Sample Preview)")
            active_filename = active_filename or "nulls.csv (Sample Preview)"
            target_col = "target"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "nulls.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id == "duplicates" and SAMPLE_DUPLICATES.exists():
        # Fallback to duplicates planted dataset to show actual duplicates diagnostics
        try:
            df, _ = load_csv(str(SAMPLE_DUPLICATES), filename="duplicates.csv (Sample Preview)")
            active_filename = active_filename or "duplicates.csv (Sample Preview)"
            target_col = "target"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "duplicates.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id == "types" and SAMPLE_TYPES.exists():
        # Fallback to types planted dataset to show actual data types diagnostics
        try:
            df, _ = load_csv(str(SAMPLE_TYPES), filename="types.csv (Sample Preview)")
            active_filename = active_filename or "types.csv (Sample Preview)"
            target_col = "target"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "types.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id in ("outliers", "outliers_advisor") and SAMPLE_OUTLIERS.exists():
        # Fallback to outliers planted dataset to show actual outliers diagnostics
        try:
            df, _ = load_csv(str(SAMPLE_OUTLIERS), filename="outliers.csv (Sample Preview)")
            active_filename = active_filename or "outliers.csv (Sample Preview)"
            target_col = "target"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "outliers.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id in ("imbalance", "imbalance_advisor") and SAMPLE_IMBALANCE.exists():
        # Fallback to imbalance planted dataset to show class distribution diagnostics
        try:
            df, _ = load_csv(str(SAMPLE_IMBALANCE), filename="imbalance.csv (Sample Preview)")
            active_filename = active_filename or "imbalance.csv (Sample Preview)"
            target_col = "target_90_10"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "imbalance.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id in ("leakage", "leakage_advisor") and SAMPLE_LEAKAGE.exists():
        # Fallback to leakage planted dataset to show data leakage diagnostics
        try:
            df, _ = load_csv(str(SAMPLE_LEAKAGE), filename="leakage.csv (Sample Preview)")
            active_filename = active_filename or "leakage.csv (Sample Preview)"
            target_col = "target"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "leakage.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id == "pipeline" and SAMPLE_PIPELINE.exists():
        try:
            df, _ = load_csv(str(SAMPLE_PIPELINE), filename="pipeline.csv (Sample Preview)")
            active_filename = active_filename or "pipeline.csv (Sample Preview)"
            target_col = "target"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "pipeline.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id == "quality_assessment" and SAMPLE_LEAKAGE.exists():
        try:
            df, _ = load_csv(str(SAMPLE_LEAKAGE), filename="leakage.csv (Sample Preview)")
            active_filename = active_filename or "leakage.csv (Sample Preview)"
            target_col = "target"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "leakage.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id in ("multi_model", "error_analysis") and SAMPLE_IMBALANCE.exists():
        try:
            df, _ = load_csv(str(SAMPLE_IMBALANCE), filename="imbalance.csv (Sample Preview)")
            active_filename = active_filename or "imbalance.csv (Sample Preview)"
            target_col = "target_90_10"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "imbalance.csv (Sample Preview)"}
        except Exception:
            df = None
    elif module_id == "explainability" and SAMPLE_EXPLAINABILITY.exists():
        try:
            df, _ = load_csv(str(SAMPLE_EXPLAINABILITY), filename="explainability.csv (Sample Preview)")
            active_filename = active_filename or "explainability.csv (Sample Preview)"
            target_col = "target"
            task_type = "classification"
            if session:
                session.df = df
                session.target_column = target_col
                session.task_type = task_type
                session.metadata = {"filename": "explainability.csv (Sample Preview)"}
        except Exception:
            df = None
    elif SAMPLE_ACCIDENT.exists():
        # Fallback to accident dataset for preview
        try:
            df, _ = load_csv(str(SAMPLE_ACCIDENT), filename="accident.csv")
            active_filename = active_filename or "accident.csv (Sample)"
            target_col = "severe_accident"
            task_type = "classification"
        except Exception:
            df = None

    issues = []
    summary_counts = {"high": 0, "medium": 0, "low": 0, "total": 0, "certain": 0, "possible": 0}
    row_loss = None

    split_info = None
    split_mode = session.split_mode if session else "random"
    split_error = None

    eval_result = None
    split_demo = None
    pipeline_data = None
    quality_report = None
    ai_consultation = None
    experiment_result = None
    autopsy_report = None
    error_profile = None
    attribution_profile = None

    if module_id in ("nulls", "nulls_advisor") and df is not None:
        from doctor.issues.nulls.advise import NullAdvisor
        detector = NullDetector()
        advisor = NullAdvisor()
        ctx = DetectionContext(target_column=target_col, task_type=task_type)
        issues = detector.detect(df, ctx=ctx)

        for iss in issues:
            summary_counts[iss.severity] = summary_counts.get(iss.severity, 0) + 1
            summary_counts[iss.certainty] = summary_counts.get(iss.certainty, 0) + 1
            summary_counts["total"] += 1

            # Attach recommendation and fill advice directly to the issue
            if iss.column and iss.column in df.columns:
                try:
                    rec = advisor.advise(iss, df, target=target_col, ctx=ctx, measure=False)
                    fill_preview = None
                    if rec.recommended in ("median", "mean"):
                        col_clean = pd.to_numeric(df[iss.column], errors="coerce").dropna()
                        if not col_clean.empty:
                            val = float(col_clean.median() if rec.recommended == "median" else col_clean.mean())
                            fill_preview = f"Fill with {rec.recommended.upper()} ({val:.2f})"
                        else:
                            fill_preview = f"Fill with {rec.recommended.upper()}"
                    elif rec.recommended == "mode":
                        mode_s = df[iss.column].dropna().mode()
                        mode_val = mode_s.iloc[0] if not mode_s.empty else "N/A"
                        fill_preview = f"Fill with MODE ('{mode_val}')"
                    elif rec.recommended == "missing_label":
                        fill_preview = "Fill with new category 'MISSING'"
                    elif rec.recommended == "add_indicator":
                        fill_preview = f"Add indicator '{iss.column}_was_missing' + fill"
                    elif rec.recommended == "drop_column":
                        fill_preview = "Drop column (>60% missing)"
                    elif rec.recommended == "drop_rows":
                        fill_preview = "Drop rows with missing target"
                    else:
                        fill_preview = f"Apply '{rec.recommended}'"

                    iss.recommendation = {
                        "option": rec.recommended,
                        "reason": rec.reason,
                        "fill_preview": fill_preview,
                        "confidence": rec.confidence,
                        "options": rec.options,
                    }
                except Exception:
                    iss.recommendation = None
            else:
                iss.recommendation = None

        if issues:
            row_loss = issues[0].evidence.get("row_loss_impact")

    elif module_id == "duplicates" and df is not None:
        from doctor.issues.duplicates.detect import DuplicateDetector
        from doctor.issues.duplicates.explain import format_duplicates_badge
        detector = DuplicateDetector()
        ctx = DetectionContext(target_column=target_col, task_type=task_type)
        issues = detector.detect(df, ctx=ctx)

        for iss in issues:
            summary_counts[iss.severity] = summary_counts.get(iss.severity, 0) + 1
            summary_counts[iss.certainty] = summary_counts.get(iss.certainty, 0) + 1
            summary_counts["total"] += 1

    elif module_id == "types" and df is not None:
        from doctor.issues.types.detect import TypeDetector
        from doctor.issues.types.advise import TypeAdvisor
        detector = TypeDetector()
        advisor = TypeAdvisor()
        ctx = DetectionContext(target_column=target_col, task_type=task_type)
        issues = detector.detect(df, ctx=ctx)

        for iss in issues:
            summary_counts[iss.severity] = summary_counts.get(iss.severity, 0) + 1
            summary_counts[iss.certainty] = summary_counts.get(iss.certainty, 0) + 1
            summary_counts["total"] += 1

            try:
                rec = advisor.advise(iss, df, target=target_col, ctx=ctx)
                iss.recommendation = {
                    "option": rec.recommended,
                    "reason": rec.reason,
                    "confidence": rec.confidence,
                    "options": rec.options,
                }
            except Exception:
                iss.recommendation = None

    elif module_id in ("outliers", "outliers_advisor") and df is not None:
        from doctor.issues.outliers.detect import OutlierDetector
        from doctor.issues.outliers.advise import OutlierAdvisor
        detector = OutlierDetector()
        advisor = OutlierAdvisor()
        ctx = DetectionContext(target_column=target_col, task_type=task_type)
        issues = detector.detect(df, ctx=ctx)

        for iss in issues:
            summary_counts[iss.severity] = summary_counts.get(iss.severity, 0) + 1
            summary_counts[iss.certainty] = summary_counts.get(iss.certainty, 0) + 1
            summary_counts["total"] += 1

            try:
                rec = advisor.advise(iss, df, target=target_col, ctx=ctx, measure=False)
                iss.recommendation = {
                    "option": rec.recommended,
                    "reason": rec.reason,
                    "confidence": rec.confidence,
                    "options": rec.options,
                }
            except Exception:
                iss.recommendation = None
    elif module_id in ("imbalance", "imbalance_advisor") and df is not None:
        from doctor.issues.imbalance.detect import ImbalanceDetector
        from doctor.issues.imbalance.advise import ImbalanceAdvisor
        detector = ImbalanceDetector()
        advisor = ImbalanceAdvisor()
        ctx = DetectionContext(target_column=target_col, task_type=task_type)
        issues = detector.detect(df, ctx=ctx)

        for iss in issues:
            summary_counts[iss.severity] = summary_counts.get(iss.severity, 0) + 1
            summary_counts[iss.certainty] = summary_counts.get(iss.certainty, 0) + 1
            summary_counts["total"] += 1

            try:
                rec = advisor.advise(iss, df, target=target_col, ctx=ctx, measure=False)
                iss.recommendation = {
                    "option": rec.recommended,
                    "reason": rec.reason,
                    "confidence": rec.confidence,
                    "options": rec.options,
                }
            except Exception:
                iss.recommendation = None

    elif module_id in ("leakage", "leakage_advisor") and df is not None:
        from doctor.issues.leakage.detect import LeakageDetector
        from doctor.issues.leakage.advise import LeakageAdvisor
        detector = LeakageDetector()
        advisor = LeakageAdvisor()
        ctx = DetectionContext(target_column=target_col, task_type=task_type)
        issues = detector.detect(df, ctx=ctx)

        for iss in issues:
            summary_counts[iss.severity] = summary_counts.get(iss.severity, 0) + 1
            summary_counts[iss.certainty] = summary_counts.get(iss.certainty, 0) + 1
            summary_counts["total"] += 1

            try:
                rec = advisor.advise(iss, df, target=target_col, ctx=ctx, measure=False)
                iss.recommendation = {
                    "option": rec.recommended,
                    "reason": rec.reason,
                    "confidence": rec.confidence,
                    "options": rec.options,
                }
            except Exception:
                iss.recommendation = None

    elif module_id == "split_eval" and df is not None:
        target = target_col or (df.columns[-1] if not df.empty else None)
        if target and target in df.columns:
            try:
                from doctor.split import SplitConfig, split_dataset
                from doctor.evaluate import evaluate_split
                from doctor.compare import run_split_order_demo

                config = SplitConfig(
                    group_column=session.split_column if split_mode == "group" else None,
                    time_column=session.split_column if split_mode == "time" else None,
                )
                evaluation_df = session.raw_df if session and session.raw_df is not None else df
                split_info = split_dataset(evaluation_df, target=target, task_type=task_type, config=config)
                if session:
                    session.record_evaluation("split_evaluation", outer_access=True)
                eval_result = evaluate_split(
                    split_info.train_df,
                    split_info.test_df,
                    target=target,
                    task_type=split_info.task_type,
                    fast=True,
                    random_seed=42,
                    group_column=config.group_column,
                    time_column=config.time_column,
                    remediation_decisions=_evaluation_decisions(session, target),
                )
                if split_mode == "random" and split_info.task_type == "classification":
                    split_demo = run_split_order_demo(evaluation_df, target=target, random_seed=42)
            except ValueError:
                split_error = "Evaluation could not use this target and partition. Check the data and split settings."
                split_info = None
                eval_result = None
                split_demo = None
            except Exception:
                split_info = None
                eval_result = None
                split_demo = None

    elif module_id == "pipeline" and df is not None:
        try:
            from doctor.pipeline import RemediationPipeline, CANONICAL_ORDER
            from doctor.base import Decision
            p = RemediationPipeline()
            base_raw_df = session.raw_df if (session and getattr(session, "raw_df", None) is not None) else df

            if session and hasattr(session, "pipeline") and session.pipeline and session.pipeline.steps:
                p = session.pipeline
                cleaned_preview = p.transform(base_raw_df)
                cmp = p.compare_before_after(base_raw_df, cleaned_preview, target_column=target_col)
            elif session and getattr(session, "decisions", None):
                for dec_dict in session.decisions:
                    if isinstance(dec_dict, dict):
                        dec = Decision(
                            issue_id=str(dec_dict.get("issue_id") or "nulls"),
                            column=dec_dict.get("column"),
                            option_id=str(dec_dict.get("option_id") or "leave"),
                            params=dec_dict.get("params") or {},
                            decided_by=str(dec_dict.get("decided_by") or "user"),
                        )
                        step = p.record_decision(dec)
                        step.fitted_params = dec_dict.get("fitted_params") or {}
                    else:
                        p.record_decision(dec_dict)
                cmp = p.compare_before_after(base_raw_df, df, target_column=target_col)
            else:
                if "price" in df.columns:
                    p.record_decision(Decision(issue_id="types", column="price", option_id="convert_to_numeric", params={}, decided_by="advisor"), train_df=df)
                if "notes" in df.columns:
                    p.record_decision(Decision(issue_id="nulls", column="notes", option_id="drop_column", params={}, decided_by="advisor"), train_df=df)
                p.record_decision(Decision(issue_id="duplicates", column=None, option_id="keep_first", params={}, decided_by="advisor"), train_df=df)
                if "price" in df.columns:
                    p.record_decision(Decision(issue_id="outliers", column="price", option_id="clip_percentile", params={"lower": 100, "upper": 2000}, decided_by="advisor"), train_df=df)
                if "target_copy" in df.columns:
                    p.record_decision(Decision(issue_id="leakage", column="target_copy", option_id="drop_column", params={}, decided_by="advisor"), train_df=df)
                cleaned_preview = p.transform(df)
                cmp = p.compare_before_after(df, cleaned_preview, target_column=target_col)

            reproduce_code = p.export_reproduce_code(active_filename or "data.csv")
            ordering_val = p.validate_ordering()

            pipeline_data = {
                "steps": [
                    {
                        "step_id": s.step_id,
                        "issue_id": s.issue_id,
                        "column": s.column,
                        "option_id": s.option_id,
                        "decided_by": s.decided_by,
                    }
                    for s in p.steps
                ],
                "canonical_order": CANONICAL_ORDER,
                "is_canonical": p.is_canonical_order(),
                "ordering_validation": ordering_val,
                "comparison": cmp,
                "reproduce_code": reproduce_code,
            }
        except Exception:
            logger.exception("Error generating pipeline view")
            pipeline_data = None

    elif module_id == "quality_assessment" and df is not None:
        try:
            from doctor.quality import DataQualityAssessor
            assessor = DataQualityAssessor()
            decisions = session.decisions if (session and hasattr(session, "decisions")) else None
            quality_report = assessor.assess(
                df,
                target_column=target_col,
                task_type=task_type,
                decisions=decisions,
                already_applied=bool(session and decisions),
            )
        except Exception:
            logger.exception("Error in quality_assessment")
            quality_report = None

        try:
            from doctor.ai_consultant import AIConsultant
            consultant = AIConsultant()
            profile_dict = session.profile if session else None
            ai_consultation = consultant.consult(
                df=df,
                profile=profile_dict,
                quality_assessment=quality_report,
                target_column=target_col,
                provider="offline",
            )
        except Exception:
            logger.exception("Error in ai_consultation")
            ai_consultation = None

    elif module_id == "multi_model" and df is not None:
        if target_col and target_col in df.columns:
            from doctor.experiment import MultiModelExperiment

            group = session.split_column if split_mode == "group" else None
            time = session.split_column if split_mode == "time" else None
            try:
                split = _diagnostic_holdout(df, target_col, task_type, session)
                decisions = _evaluation_decisions(session, target_col)
                if session:
                    session.record_evaluation("model_comparison", outer_access=True)
                experiment_result = MultiModelExperiment().run_experiment(
                    split.train_df, split.test_df, target_col, task_type=split.task_type,
                    group_column=group, time_column=time,
                    remediation_decisions=decisions,
                )
            except ValueError:
                split_error = "Model comparison could not score the selected partitions and cleaning decisions."
            except Exception:
                logger.exception("Error in multi_model experiment")
                split_error = "Model comparison could not be completed."

            if experiment_result and split_mode == "random":
                try:
                    from doctor.pipeline import fit_evaluation_remediation
                    from doctor.simulator import ProductionStressSimulator

                    clean_train, clean_test = fit_evaluation_remediation(
                        split.train_df, split.test_df, target_col, decisions,
                    )
                    sim = ProductionStressSimulator(random_seed=42)
                    autopsy_report = sim.run_autopsy_battery(
                        raw_train=split.train_df,
                        raw_test=split.test_df,
                        clean_train=clean_train,
                        clean_test=clean_test,
                        target_column=target_col,
                    )
                except ValueError:
                    autopsy_report = None
                except Exception:
                    logger.exception("Error in simulator")
                    autopsy_report = None

    elif module_id == "error_analysis" and df is not None:
        if target_col and target_col in df.columns:
            try:
                from doctor.diagnostics import ModelErrorAnalyzer
                from doctor.evaluate import Preprocessor, optimal_n_jobs
                from doctor.pipeline import fit_evaluation_remediation
                from sklearn.ensemble import RandomForestClassifier
                split = _diagnostic_holdout(df, target_col, task_type, session)
                if session:
                    session.record_evaluation("error_analysis", outer_access=True)
                tr, te = fit_evaluation_remediation(
                    split.train_df, split.test_df, target_col, _evaluation_decisions(session, target_col),
                    split_column=session.split_column if split_mode != "random" else None,
                )

                if tr is not None and te is not None and len(tr) >= 10 and len(te) >= 2 and tr[target_col].nunique() >= 2 and not (
                    tr[target_col].nunique() > 20 and pd.api.types.is_numeric_dtype(tr[target_col])
                ):
                    y_raw = tr[target_col].copy()
                    if not set(y_raw.unique()).issubset({0, 1}):
                        pos_val = y_raw.value_counts().index[-1]
                        tr[target_col] = (tr[target_col] == pos_val).astype(int)
                        te[target_col] = (te[target_col] == pos_val).astype(int)

                    if tr.drop(columns=[target_col]).shape[1] > 0:
                        prep = Preprocessor(max_categories=25, impute_strategy="median")
                        X_tr = prep.fit_transform(tr.drop(columns=[target_col]))
                        y_tr = tr[target_col].values
                        clf = RandomForestClassifier(n_estimators=40, max_depth=5, random_state=42, n_jobs=optimal_n_jobs(len(tr)))
                        clf.fit(X_tr.values, y_tr)
                        analyzer = ModelErrorAnalyzer(top_n_errors=5)
                        error_profile = analyzer.analyze(
                            clf,
                            te,
                            target_column=target_col,
                            feature_columns=prep.encoded_columns,
                            preprocessor=prep,
                        )
            except ValueError:
                split_error = "Error Analysis could not score the selected partitions and cleaning decisions."
            except Exception:
                logger.exception("Error running error_analysis module")
                split_error = "Error Analysis could not be completed."
                error_profile = None

    elif module_id == "explainability" and df is not None:
        if target_col and target_col in df.columns:
            try:
                from doctor.explainability import ModelExplainer
                explainer = ModelExplainer(n_repeats=5, random_state=42)
                tr = _diagnostic_holdout(df, target_col, task_type, session).train_df
                if len(tr) >= 10:
                    if session:
                        session.record_evaluation("attribution", outer_access=False)
                    attribution_profile = explainer.explain(
                        tr, target_column=target_col,
                        group_column=session.split_column if split_mode == "group" else None,
                        time_column=session.split_column if split_mode == "time" else None,
                        remediation_decisions=_evaluation_decisions(session, target_col),
                    )
            except ValueError:
                split_error = "Explainability could not score the selected validation partition and cleaning decisions."
                attribution_profile = None
            except Exception:
                logger.exception("Error running explainability module")
                attribution_profile = None

    def badge_formatter(evidence: dict) -> str:
        kind = evidence.get("kind", "")
        subtype = evidence.get("subtype", "")
        if subtype in ("impossible_values", "unit_mixup", "extreme_tail") or "is_skewed" in evidence:
            from doctor.issues.outliers.explain import format_outliers_badge
            from doctor.base import Issue
            mock_iss = Issue(
                module_id="outliers",
                column=None,
                severity="high" if subtype == "impossible_values" else "medium",
                certainty="certain" if subtype == "impossible_values" else "possible",
                title="",
                description="",
                evidence=evidence,
            )
            return format_outliers_badge(mock_iss)
        elif kind in ("text_number", "ambiguous_date", "date", "boolean", "constant", "id_like", "high_cardinality", "mixed_type"):
            from doctor.issues.types.explain import format_types_badge
            return format_types_badge(evidence)
        elif "imbalance_ratio" in evidence or "minority_share" in evidence or evidence.get("kind") == "imbalance":
            from doctor.issues.imbalance.explain import format_imbalance_badge
            return format_imbalance_badge(evidence)
        elif "leak_type" in evidence or evidence.get("kind") == "leakage" or evidence.get("subtype") in ("target_copy", "target_scaled", "target_inverted", "index_leak", "time_order_risk"):
            from doctor.issues.leakage.explain import format_leakage_badge
            return format_leakage_badge(evidence)
        elif "kind" in evidence:
            from doctor.issues.duplicates.explain import format_duplicates_badge
            return format_duplicates_badge(evidence)
        return format_evidence_badge(evidence)


    return templates.TemplateResponse(
        request=request,
        name="module.html",
        context={
            "active_filename": active_filename,
            "current_page": module_id,
            "modules": get_all_modules(),
            "module": module,
            "issues": issues,
            "summary_counts": summary_counts,
            "row_loss": row_loss,
            "split_info": split_info,
            "split_mode": split_mode,
            "has_cleaning_decisions": bool(session and session.decisions),
            "can_export_experiment": bool(session and session.raw_df is not None and session.target_column),
            "split_error": split_error,
            "eval_result": eval_result,
            "split_demo": split_demo,
            "pipeline_data": pipeline_data,
            "quality_report": quality_report,
            "ai_consultation": ai_consultation,
            "experiment_result": experiment_result,
            "autopsy_report": autopsy_report,
            "error_profile": error_profile,
            "attribution_profile": attribution_profile,
            "target_col": target_col,
            "has_data": df is not None,
            "format_badge": badge_formatter,
            "eli5_guide": get_eli5_guide(module_id),
        }
    )


class ConsultationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    provider: Literal["offline", "openai", "gemini", "auto"] = "offline"
    api_key: SecretStr | None = None


class StressRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stress_id: Literal[
        "all", "covariate_drift", "outage_missingness", "category_shock", "extreme_tail_surge"
    ] = "all"


@router.post("/api/experiment/export")
def export_core_experiment(request: Request):
    from doctor.export import build_experiment

    session = get_session(request.cookies.get("session_id"))
    if not session or session.raw_df is None or not session.target_column:
        raise HTTPException(status_code=409, detail="Upload a dataset and lock its target first.")
    try:
        target = session.target_column
        raw = session.raw_df
        config = _diagnostic_config(session)
        split = _diagnostic_holdout(raw, target, session.task_type, session)
        session.record_evaluation("experiment_export", outer_access=True)
        spec = build_experiment(raw, split, config, _evaluation_decisions(session, target))
        return JSONResponse(spec, headers={"Content-Disposition": 'attachment; filename="experiment.json"'})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/api/ai-consultation")
def post_ai_consultation(request: Request, body: ConsultationRequest = ConsultationRequest()):
    """Interactive endpoint to trigger fresh AI Doctor consultation with custom provider/key."""
    session_id = request.cookies.get("session_id")
    session = get_session(session_id)
    if not session or session.df is None:
        from doctor.loader import load_csv
        if SAMPLE_LEAKAGE.exists():
            df, _ = load_csv(str(SAMPLE_LEAKAGE), filename="leakage.csv")
            target_col = "target"
        else:
            return JSONResponse(status_code=400, content={"error": "No dataset uploaded or found in session."})
    else:
        df = session.df
        target_col = session.target_column

    try:
        from doctor.quality import DataQualityAssessor
        from doctor.ai_consultant import AIConsultant

        assessor = DataQualityAssessor()
        if target_col and session:
            df = _diagnostic_holdout(df, target_col, session.task_type, session).train_df
        decisions = getattr(session, "decisions", None)
        quality_report = assessor.assess(
            df,
            target_column=target_col,
            decisions=decisions,
            already_applied=False,
        )

        consultant = AIConsultant()
        report = consultant.consult(
            df=df,
            quality_assessment=quality_report,
            target_column=target_col,
            provider=body.provider,
            api_key_override=body.api_key.get_secret_value() if body.api_key else None,
        )
        return JSONResponse(status_code=200, content={"status": "success", "report": report.to_dict()})
    except Exception as e:
        logger.exception("Error in /api/ai-consultation: %s", e)
        return JSONResponse(status_code=500, content={"status": "error", "message": "Unable to complete AI consultation."})


@router.post("/api/simulate-crash")
def post_simulate_crash(request: Request, body: StressRequest = StressRequest()):
    """Executes on-demand production crash simulation across stress vectors."""
    session_id = request.cookies.get("session_id")
    session = get_session(session_id)
    if not session or session.df is None:
        if SAMPLE_LEAKAGE.exists():
            df, _ = load_csv(str(SAMPLE_LEAKAGE), filename="leakage.csv")
            target_col = "target"
        else:
            return JSONResponse(status_code=400, content={"error": "No active dataset."})
    else:
        df = session.df
        target_col = session.target_column
        if not target_col and session.task_type == "unsupervised":
            return JSONResponse(
                status_code=200,
                content={
                    "status": "unavailable",
                    "message": "Crash simulation requires a locked target column (currently set to Unsupervised mode).",
                },
            )

    stress_id = body.stress_id

    target = target_col or (df.columns[-1] if not df.empty else None)
    if not target or target not in df.columns:
        return JSONResponse(
            status_code=200,
            content={"status": "unavailable", "message": "Target column not available for crash simulation."},
        )

    try:
        from doctor.pipeline import fit_evaluation_remediation
        from doctor.simulator import ProductionStressSimulator
        split = _diagnostic_holdout(df, target, session.task_type if session else None, session)
        if session:
            session.record_evaluation("stress_simulation", outer_access=True)
        raw_tr, raw_te = split.train_df, split.test_df
        if len(raw_tr) < 10 or len(raw_te) < 2:
            return JSONResponse(status_code=200, content={"status": "unavailable", "message": "Insufficient rows to run crash simulation."})
        split_column = session.split_column if session and session.split_mode != "random" else None
        tr, te = fit_evaluation_remediation(
            raw_tr, raw_te, target, _evaluation_decisions(session, target), split_column=split_column,
        )
        if split_column:
            raw_tr = raw_tr.drop(columns=split_column)
            raw_te = raw_te.drop(columns=split_column)

        sim = ProductionStressSimulator(random_seed=42)
        if stress_id in ("covariate_drift", "outage_missingness", "category_shock", "extreme_tail_surge"):
            res = sim.run_stress_vector(stress_id, raw_tr, raw_te, tr, te, target)
            return JSONResponse(status_code=200, content={"status": "success", "single_result": res.to_dict()})
        else:
            battery = sim.run_autopsy_battery(raw_tr, raw_te, tr, te, target)
            return JSONResponse(status_code=200, content={"status": "success", "battery_report": battery.to_dict()})
    except ValueError as e:
        return JSONResponse(status_code=200, content={"status": "unavailable", "message": str(e)})
    except Exception as e:
        logger.exception("Error in /api/simulate-crash: %s", e)
        return JSONResponse(status_code=500, content={"status": "error", "message": "Crash simulation encountered an unexpected error."})


def _generate_passport_bytes(request: Request) -> tuple[bytes, str]:
    """Shared helper to build Dataset Medical Passport PDF bytes safely."""
    session_id = request.cookies.get("session_id")
    session = get_session(session_id)
    if not session or session.df is None:
        if SAMPLE_ACCIDENT.exists():
            df, _ = load_csv(str(SAMPLE_ACCIDENT), filename="accident.csv")
            filename = "accident.csv"
            target_col = "severe_accident" if "severe_accident" in df.columns else None
            task_type = "classification"
        else:
            raise HTTPException(status_code=400, detail="No active dataset available for passport generation.")
    else:
        df = session.df
        filename = (session.metadata.get("filename") if session.metadata else None) or "dataset.csv"
        target_col = session.target_column if (session.target_column and session.target_column in df.columns) else None
        task_type = session.task_type

    from doctor.quality import DataQualityAssessor
    from doctor.ai_consultant import AIConsultant
    from doctor.passport import DatasetMedicalPassport

    assessor = DataQualityAssessor()
    decisions = getattr(session, "decisions", None)
    quality = assessor.assess(
        df,
        target_column=target_col,
        task_type=task_type,
        decisions=decisions,
        already_applied=bool(session and decisions),
    )

    consultant = AIConsultant()
    profile_dict = session.profile if session else None
    ai_report = consultant.consult(
        df=df,
        profile=profile_dict,
        quality_assessment=quality,
        target_column=target_col,
        provider="offline",
    )

    passport = DatasetMedicalPassport()
    pdf_bytes = passport.generate_pdf(
        df=df,
        filename=filename,
        target_column=target_col,
        task_type=task_type,
        quality_assessment=quality,
        ai_consultation=ai_report,
    )
    return bytes(pdf_bytes), filename


@router.get("/passport/download")
def download_medical_passport(request: Request):
    """Generates and streams cryptographic Dataset Medical Passport PDF as attachment."""
    pdf_bytes, filename = _generate_passport_bytes(request)
    clean_fn = Path(filename).stem
    safe_dl_name = f"Dataset_Medical_Passport_{clean_fn}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_dl_name}"',
            "Cache-Control": "no-cache",
        },
    )


@router.get("/passport/preview")
def preview_medical_passport(request: Request):
    """Streams cryptographic Dataset Medical Passport PDF inline in browser."""
    pdf_bytes, _ = _generate_passport_bytes(request)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'inline; filename="Dataset_Medical_Passport.pdf"',
            "Cache-Control": "no-cache",
        },
    )



