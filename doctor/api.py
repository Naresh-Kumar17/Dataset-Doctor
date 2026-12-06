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
from dataclasses import asdict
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

    def evaluate(self, fast_mode: bool = False) -> EvalResult:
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
        self.last_eval_result = evaluate_model(
            self.train_df,
            self.test_df,
            target=self.target,
            task_type=self.task_type or "classification",
            fast=fast_mode,
            random_seed=config.random_state,
            group_column=config.group_column,
            time_column=config.time_column,
            remediation_decisions=self.pipeline.decisions if self.pipeline else None,
        )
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
        explain_train = self.train_df
        if self.pipeline and self.pipeline.steps:
            if config.group_column or config.time_column:
                raise ValueError("Structured attribution requires fold-specific remediation.")
            explain_train = self.pipeline.transform(self.train_df, is_test=False)

        explainer = ModelExplainer(n_repeats=n_repeats, random_state=random_state)
        return explainer.explain(
            explain_train, target_column=self.target,
            group_column=config.group_column, time_column=config.time_column,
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
        ctx = DetectionContext(target_column=self.target, task_type=self.task_type)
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
            rec = outlier_adv.advise(iss, curr_df, target=self.target, ctx=ctx)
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
        assessment = self.audit() if not self.last_assessment else self.last_assessment
        profile_obj = self.profile()
        profile_dict = asdict(profile_obj) if profile_obj is not None else {}
        return consultant.consult(
            df=self.df,
            profile=profile_dict,
            quality_assessment=assessment,
            target_column=self.target,
            provider=provider,
            api_key_override=api_key,
        )

    def export_script(self, out_path: Union[str, Path] = "reproduce.py") -> str:
        """Exports a standalone reproduce.py script with all learned parameters."""
        code_str = self.pipeline.export_reproduce_code()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(code_str)
        return code_str

