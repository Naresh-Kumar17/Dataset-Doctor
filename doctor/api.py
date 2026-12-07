"""
Dataset Doctor: Python Core SDK (Phase 18).
Provides a unified, headless Python interface for scripts, notebooks, and pipelines:
- DatasetDoctor.from_csv(path, target=None)
- doc.profile()
- doc.audit()
- doc.split()
- doc.evaluate()
- doc.check_leakage()
- doc.explain()
- doc.auto_remediate()
"""
from datetime import datetime, timezone
from threading import RLock
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from doctor.base import DetectionContext, Issue
from doctor.loader import load_csv, DatasetLoadConfig
from doctor.profile import profile_dataset, DatasetProfile
from doctor.split import split_dataset, SplitConfig
from doctor.evaluate import evaluate_model, EvalResult
from doctor.pipeline import RemediationPipeline
from doctor.quality import DataQualityAssessor, QualityAssessment
from doctor.issues.leakage.detect import LeakageDetector
from doctor.explainability import ModelExplainer, AttributionProfile


class DatasetDoctor:
    """
    Headless SDK interface for Dataset Doctor.
    Enforces the 'Split First, Protect Test Always' discipline.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        target: Optional[str] = None,
        task_type: Optional[str] = None,
        filename: Optional[str] = None,
    ):
        self.df = df.copy()
        self.target = target
        self.task_type = task_type
        self.filename = filename or "dataset.csv"

        # Split state
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.split_config: Optional[SplitConfig] = None

        # Evaluator & pipeline state
        self.pipeline: RemediationPipeline = RemediationPipeline()
        self.last_assessment: Optional[QualityAssessment] = None
        self.last_eval_result: Optional[EvalResult] = None
        self.evaluation_history: list[dict] = []
        self._evaluation_lock = RLock()
        self._outer_accessed = False
        self._final_closed = False

        # Auto-detect task type if target given but task_type not specified
        if self.target and self.target in self.df.columns and not self.task_type:
            target_series = self.df[self.target].dropna()
            n_unique = target_series.nunique()
            if n_unique == 2 or pd.api.types.is_object_dtype(target_series) or pd.api.types.is_string_dtype(target_series):
                self.task_type = "classification"
            elif pd.api.types.is_numeric_dtype(target_series) and n_unique > 20:
                self.task_type = "regression"
            else:
                self.task_type = "classification"

    @classmethod
    def from_csv(
        cls,
        path: Union[str, Path],
        target: Optional[str] = None,
        config: Optional[DatasetLoadConfig] = None,
    ) -> "DatasetDoctor":
        """Loads a dataset safely with encoding detection and boundary validation."""
        path_obj = Path(path)
        df, _ = load_csv(str(path_obj), filename=path_obj.name, config=config)
        return cls(df, target=target, filename=path_obj.name)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        target: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> "DatasetDoctor":
        """Creates an SDK instance from an existing in-memory DataFrame."""
        return cls(df, target=target, task_type=task_type)

    def profile(self) -> DatasetProfile:
        """Generates an honest schema, null tokens, and distributional profile."""
        return profile_dataset(self.df, target_column=self.target)

    def audit(self, allow_override: bool = False) -> QualityAssessment:
        """
        Executes complete cross-module risk matrix assessment across all 6 diagnostic domains.
        Calculates 0-100 overall Data Quality Score and checks training blockers.
        """
        assessor = DataQualityAssessor()
        assessment = assessor.assess(
            self.df,
            target_column=self.target,
            task_type=self.task_type,
            decisions=self.pipeline.decisions,
        )
        self.last_assessment = assessment
        return assessment

    def check_leakage(self) -> List[Issue]:
        """Runs fast single-feature correlation and target duplicate leakage detection."""
        detector = LeakageDetector()
        ctx = DetectionContext(target_column=self.target, task_type=self.task_type)
        return detector.detect(self.df, ctx=ctx)

    def split(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True,
        *,
        group_column: Optional[str] = None,
        time_column: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Executes a deterministic train/test split.
        Locks the test partition cryptographically and preserves it strictly.
        """
        config = SplitConfig(
            test_size=test_size,
            random_state=random_state,
            stratify=stratify if self.task_type == "classification" else False,
            group_column=group_column,
            time_column=time_column,
        )
        split_res = split_dataset(
            self.df,
            target=self.target,
            task_type=self.task_type,
            config=config,
        )
        self.split_config = config
        self.train_df = split_res.train_df
        self.test_df = split_res.test_df
        return self.train_df, self.test_df

    def evaluate(self, fast_mode: bool = False, *, purpose: str = "legacy") -> EvalResult:
        """
        Trains fixed baseline model strictly on train partition and evaluates
        against the untouched, locked test partition with 5-fold CV noise bounds.
        Applies fitted pipeline steps cleanly (is_test=False on train, is_test=True on test).
        """
        if self.train_df is None or self.test_df is None:
            self.split()

        assert self.train_df is not None and self.test_df is not None
        assert self.target is not None, "Evaluation requires target column to be set."

        config = self.split_config or SplitConfig()
        if purpose not in {"legacy", "exploratory", "final"}:
            raise ValueError("Choose legacy, exploratory or final evaluation.")
        with self._evaluation_lock:
            train, test = self.train_df, self.test_df
            if purpose == "exploratory":
                development = split_dataset(train, self.target, self.task_type, config=config)
                train, test = development.train_df, development.test_df
            elif self._final_closed or (purpose == "final" and self._outer_accessed):
                raise ValueError("Final evaluation requires a previously unused outer holdout.")
            if purpose != "exploratory":
                self._outer_accessed = True
            if purpose == "final":
                self._final_closed = True
            decisions = list(self.pipeline.decisions) if self.pipeline else []
            event = {
                "at": datetime.now(timezone.utc).isoformat(), "purpose": purpose,
                "scored_rows": len(test), "outer_access": purpose != "exploratory",
                "decisions": [(d.issue_id, d.column, d.option_id) for d in decisions],
                "status": "started",
            }
            self.evaluation_history.append(event)
            try:
                self.last_eval_result = evaluate_model(
                    train, test, target=self.target, task_type=self.task_type or "classification",
                    fast=fast_mode, random_seed=config.random_state,
                    group_column=config.group_column, time_column=config.time_column,
                    remediation_decisions=decisions,
                )
            except Exception:
                event["status"] = "failed"
                raise
            event["status"] = "completed"
            return self.last_eval_result

    def explain(self, n_repeats: int = 5, random_state: int = 42) -> AttributionProfile:
        """
        Calculates leak-free permutation feature attribution on validation folds only.
        Test partition is strictly never permuted or snooped.
        """
        if self.train_df is None:
            self.split()

        assert self.train_df is not None
        assert self.target is not None, "Explainability requires target column to be set."

        config = self.split_config or SplitConfig()
        explainer = ModelExplainer(n_repeats=n_repeats, random_state=random_state)
        return explainer.explain(
            self.train_df, target_column=self.target,
            group_column=config.group_column, time_column=config.time_column,
            remediation_decisions=self.pipeline.decisions if self.pipeline else None,
        )

    def auto_remediate(self) -> RemediationPipeline:
        """
        Builds a canonical RemediationPipeline fitted strictly on train_df (split-first)
        and advances stage outputs sequentially in causal canonical order.
        """
        from doctor.issues.nulls.detect import NullDetector
        from doctor.issues.nulls.advise import NullAdvisor
        from doctor.issues.duplicates.detect import DuplicateDetector
        from doctor.issues.duplicates.advise import DuplicateAdvisor
        from doctor.issues.types.detect import TypeDetector
        from doctor.issues.types.advise import TypeAdvisor
        from doctor.issues.outliers.detect import OutlierDetector
        from doctor.issues.outliers.advise import OutlierAdvisor
        from doctor.issues.leakage.detect import LeakageDetector
        from doctor.issues.leakage.advise import LeakageAdvisor
        from doctor.base import Decision

        if self.target and (self.train_df is None or self.test_df is None):
            self.split()

        fit_source = self.train_df if self.train_df is not None else self.df
        curr_df = fit_source.copy()
        config = self.split_config or SplitConfig()
        ctx = DetectionContext(target_column=self.target, task_type=self.task_type,
                               group_column=config.group_column, time_column=config.time_column,
                               random_seed=config.random_state)
        pipe = RemediationPipeline()

        # Step 1a: Types normalization (numeric, dates, booleans, constant) before deduplication
        # Defer id_like column drops until after DuplicateDetector runs so entity identities aren't collapsed
        type_issues = TypeDetector().detect(curr_df, ctx)
        type_adv = TypeAdvisor()
        deferred_id_drops = []
        for iss in type_issues:
            rec = type_adv.advise(iss, curr_df, target=self.target, ctx=ctx)
            if rec.recommended != "leave":
                ev_kind = (iss.evidence or {}).get("kind")
                if rec.recommended == "drop_column" and ev_kind == "id_like":
                    deferred_id_drops.append((iss.column, rec.recommended))
                else:
                    pipe.record_decision(Decision(issue_id="types", column=iss.column, option_id=rec.recommended, params={}, decided_by="recommended_accepted"), fit_source)
        curr_df = pipe.transform(fit_source, is_test=False) if pipe.steps else fit_source.copy()

        # Step 2: Duplicates (evaluated while entity ID columns are still present)
        dup_issues = DuplicateDetector().detect(curr_df, ctx)
        dup_adv = DuplicateAdvisor()
        for iss in dup_issues:
            rec = dup_adv.advise(iss, curr_df, target=self.target, ctx=ctx)
            if rec.recommended != "leave":
                params = {"target_column": self.target} if rec.recommended == "drop_all_conflicting" and self.target else {}
                pipe.record_decision(Decision(issue_id="duplicates", column=iss.column, option_id=rec.recommended, params=params, decided_by="recommended_accepted"), fit_source)
        for col_name, opt in deferred_id_drops:
            pipe.record_decision(Decision(issue_id="types", column=col_name, option_id=opt, params={}, decided_by="recommended_accepted"), fit_source)
        curr_df = pipe.transform(fit_source, is_test=False) if pipe.steps else fit_source.copy()

        # Step 3: Nulls (only auto-null confirmed tokens, never ambiguous 'NA' on possible issues)
        null_issues = NullDetector().detect(curr_df, ctx)
        null_adv = NullAdvisor()
        for iss in null_issues:
            ev = iss.evidence or {}
            tokens = ["" if t == "<empty>" else t for t in (ev.get("hidden_token_counts") or {}).keys() if t != "NA" or iss.certainty == "certain"]
            sentinels = []
            if iss.certainty == "certain":
                try:
                    sentinels = [float(s) for s in (ev.get("sentinel_counts") or {}).keys()]
                except Exception:
                    sentinels = []
            rec = null_adv.advise(iss, curr_df, target=self.target, ctx=ctx, measure=False)
            if rec.recommended != "leave":
                pipe.record_decision(
                    Decision(issue_id="nulls", column=iss.column, option_id=rec.recommended, params={"tokens_to_null": tokens + sentinels}, decided_by="recommended_accepted"),
                    fit_source,
                )
        curr_df = pipe.transform(fit_source, is_test=False) if pipe.steps else fit_source.copy()

        # Step 4: Outliers
        outlier_issues = OutlierDetector().detect(curr_df, ctx)
        outlier_adv = OutlierAdvisor()
        for iss in outlier_issues:
            rec = outlier_adv.advise(iss, curr_df, target=self.target, ctx=ctx,
                                     measure=not (ctx.group_column or ctx.time_column))
            if rec.recommended != "leave":
                pipe.record_decision(Decision(issue_id="outliers", column=iss.column, option_id=rec.recommended, params={}, decided_by="recommended_accepted"), fit_source)
        curr_df = pipe.transform(fit_source, is_test=False) if pipe.steps else fit_source.copy()

        # Step 5: Leakage
        leak_issues = LeakageDetector().detect(curr_df, ctx)
        leak_adv = LeakageAdvisor()
        for iss in leak_issues:
            rec = leak_adv.advise(iss, curr_df, target=self.target, ctx=ctx)
            if rec.recommended == "drop_column" and iss.certainty == "certain":
                pipe.record_decision(Decision(issue_id="leakage", column=iss.column, option_id=rec.recommended, params={}, decided_by="recommended_accepted"), fit_source)

        self.pipeline = pipe
        return self.pipeline

    def ai_consult(
        self,
        provider: str = "offline",
        api_key: Optional[str] = None,
    ) -> Any:
        """
        Invokes the AI Diagnostic Consultant to produce a clinical discharge summary,
        semantic leakage review, and production survival forecast.
        """
        from doctor.ai_consultant import AIConsultant
        consultant = AIConsultant()
        if self.target and self.train_df is None:
            self.split()
        source = self.train_df if self.train_df is not None else self.df
        assessment = DataQualityAssessor().assess(
            source, target_column=self.target, task_type=self.task_type, decisions=self.pipeline.decisions,
        )
        return consultant.consult(
            df=source,
            quality_assessment=assessment,
            target_column=self.target,
            provider=provider,
            api_key_override=api_key,
        )

    def export_script(self, out_path: Union[str, Path] = "reproduce.py") -> str:
        """Export fitted cleaning steps for a CSV."""
        code_str = self.pipeline.export_reproduce_code()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(code_str)
        return code_str

    def export_experiment(self, out_path: Union[str, Path], *, fast: bool = False) -> dict:
        """Evaluate and export a versioned replay specification for the core model."""
        import json
        from doctor.export import build_experiment

        if self.train_df is None or self.test_df is None:
            self.split()
        config = self.split_config or SplitConfig()
        # Re-derive the split from the original frame so mutable SDK partition views
        # cannot be mistaken for the recorded input.
        split = split_dataset(self.df, self.target, self.task_type, config=config)
        with self._evaluation_lock:
            if self._final_closed:
                raise ValueError("The outer holdout was already consumed by a final evaluation.")
            self._outer_accessed = True
            self.evaluation_history.append({
                "at": datetime.now(timezone.utc).isoformat(), "purpose": "export",
                "outer_access": True, "status": "requested",
                "decisions": [(d.issue_id, d.column, d.option_id) for d in self.pipeline.decisions],
            })
            spec = build_experiment(self.df, split, config, self.pipeline.decisions, fast=fast)
        Path(out_path).write_text(json.dumps(spec, indent=2, allow_nan=False), encoding="utf-8")
        return spec

