"""
Dataset Doctor: Unified Data-to-Model Quality Assessment (Phase 14).
Rules:
- Aggregates diagnostic findings across all 6 diagnostic domains:
  Nulls, Duplicates, Types, Outliers, Imbalance, Leakage.
- Computes an evidence-weighted Data Quality Score (0 - 100).
- Enforces strict training readiness gates: Unresolved critical issues (target leakage,
  target corruption) strictly block model training unless overridden with explicit confirmation.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from doctor.base import Decision, DetectionContext, Issue
from doctor.issues.nulls.detect import NullDetector
from doctor.issues.duplicates.detect import DuplicateDetector
from doctor.issues.types.detect import TypeDetector
from doctor.issues.outliers.detect import OutlierDetector
from doctor.issues.imbalance.detect import ImbalanceDetector
from doctor.issues.leakage.detect import LeakageDetector


@dataclass
class DomainSummary:
    domain_id: str
    domain_name: str
    status: str  # "CLEAN", "WARNING", "CRITICAL"
    total_issues: int
    unresolved_issues: int
    resolved_issues: int
    findings: List[str] = field(default_factory=list)


@dataclass
class QualityAssessment:
    overall_score: int  # 0 to 100
    readiness: str  # "TRAINING_READY", "NEEDS_ATTENTION", "BLOCKED_CRITICAL"
    domain_summaries: Dict[str, DomainSummary]
    critical_blockers: List[str]
    unresolved_issues: List[Issue]
    total_issues_found: int
    total_issues_resolved: int
    raw_issues: Dict[str, List[Issue]] = field(default_factory=dict)
    letter_grade: str = "A"
    layman_verdict: str = "HEALTHY"
    layman_summary: str = ""
    data_score: Optional[int] = None

    def can_train_model(self, allow_override: bool = False) -> Tuple[bool, str]:
        """
        Determines whether the dataset passes the gate to proceed to model training.
        """
        if self.readiness == "BLOCKED_CRITICAL":
            if allow_override:
                return True, "Model training allowed via explicit user override (high risk)."
            blockers_str = "; ".join(self.critical_blockers)
            return False, f"Model training BLOCKED due to critical integrity hazards: {blockers_str}"
        elif self.readiness == "NEEDS_ATTENTION":
            if allow_override or self.overall_score >= 60:
                return True, "Proceeding with caution; unaddressed warnings remain."
            return False, "Model training paused: Significant unaddressed data anomalies remain."
        return True, "Dataset passes all quality checks. Ready for leak-free model training."

    @property
    def quality_score(self) -> int:
        return self.overall_score

    @property
    def can_train(self) -> bool:
        can, _ = self.can_train_model()
        return can

    @property
    def blocker_reasons(self) -> List[str]:
        return self.critical_blockers


POLICY_ONLY_OPTIONS = {
    "keep_with_acknowledgement",
    "time_split",
    "group_split",
    "class_weight",
    "threshold_tuning",
    "deduplicate_before_split",
}


def _classify_issue_penalty(
    dom_id: str,
    iss: Issue,
    target_column: Optional[str],
) -> Tuple[int, bool, bool, Optional[str]]:
    """
    Returns (penalty, is_critical, is_warning, blocker_msg) for a single unresolved issue.
    """
    is_informational = (
        iss.certainty == "possible"
        or iss.evidence.get("kind") == "id_like"
        or (dom_id == "imbalance" and iss.evidence.get("minority_share", 0.0) >= 0.15)
    )
    if dom_id == "leakage" and iss.severity == "high":
        if iss.certainty == "possible":
            return 6, False, True, None
        return 25, True, False, f"Direct target leakage in column '{iss.column}' ({iss.title})"
    if iss.severity == "high":
        blocker = None
        crit = False
        if dom_id == "nulls" and iss.column == target_column:
            crit = True
            blocker = f"Target column '{target_column}' contains unhandled missing values"
        return 15, crit, True, blocker
    if not is_informational:
        if iss.severity == "medium":
            return 6, False, True, None
        return 2, False, False, None
    return 0, False, False, None


class DataQualityAssessor:
    """
    Evaluates dataset readiness across all 6 diagnostic dimensions.
    """
    def __init__(self):
        self._null_detector = NullDetector()
        self._duplicate_detector = DuplicateDetector()
        self._type_detector = TypeDetector()
        self._outlier_detector = OutlierDetector()
        self._imbalance_detector = ImbalanceDetector()
        self._leakage_detector = LeakageDetector()

    def assess(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        task_type: Optional[str] = None,
        decisions: Optional[List[Decision]] = None,
        precomputed_issues: Optional[Dict[str, List[Issue]]] = None,
        already_applied: bool = False,
    ) -> QualityAssessment:
        ctx = DetectionContext(target_column=target_column, task_type=task_type or "classification")

        # 1. Run all 6 detectors (or use precomputed_issues if already scanned)
        if precomputed_issues is not None:
            all_detected = precomputed_issues
        else:
            null_issues = self._null_detector.detect(df, ctx=ctx)
            dup_issues = self._duplicate_detector.detect(df, ctx=ctx)
            type_issues = self._type_detector.detect(df, ctx=ctx)
            outlier_issues = self._outlier_detector.detect(df, ctx=ctx)
            imbalance_issues = self._imbalance_detector.detect(df, ctx=ctx) if target_column else []
            leakage_issues = self._leakage_detector.detect(df, ctx=ctx) if target_column else []

            all_detected = {
                "nulls": null_issues,
                "duplicates": dup_issues,
                "types": type_issues,
                "outliers": outlier_issues,
                "imbalance": imbalance_issues,
                "leakage": leakage_issues,
            }

        # 2. Check resolved issues via decisions (supports both Decision objects and dicts)
        decisions_list = decisions or []
        resolved_rules: List[Tuple[str, Optional[str], Optional[set]]] = []
        for dec in decisions_list:
            if isinstance(dec, dict):
                opt_id = str(dec.get("option_id") or "")
                iss_id = str(dec.get("issue_id") or "")
                col = dec.get("column")
            else:
                opt_id = str(getattr(dec, "option_id", None) or "")
                iss_id = str(getattr(dec, "issue_id", None) or "")
                col = getattr(dec, "column", None)

            if opt_id in ("leave", "skip"):
                continue

            # When evaluating an already-mutated DataFrame, data-cleaning decisions never hide active flaws still present in df
            if already_applied and opt_id not in POLICY_ONLY_OPTIONS:
                continue

            domain = iss_id
            allowed_subtypes: Optional[set] = None
            if iss_id.startswith("leak"):
                domain = "leakage"
            elif iss_id.startswith("null"):
                domain = "nulls"
            elif iss_id.startswith("dup"):
                domain = "duplicates"
                if opt_id in ("keep_first", "keep_last"):
                    allowed_subtypes = {"exact"}
                elif opt_id == "normalize_and_drop":
                    allowed_subtypes = {"exact", "near"}
                elif opt_id == "drop_all_conflicting":
                    allowed_subtypes = {"conflicting"}
            elif iss_id.startswith("type"):
                domain = "types"
            elif iss_id.startswith("outlier"):
                domain = "outliers"
                if opt_id == "set_to_null":
                    allowed_subtypes = {"impossible_values"}
            elif iss_id.startswith("imbalance"):
                domain = "imbalance"

            resolved_rules.append((domain, col, allowed_subtypes))

        def _is_issue_resolved(dom_id: str, iss: Issue) -> bool:
            ev = iss.evidence or {}
            iss_kind = ev.get("subtype") or ev.get("kind")
            for dec_dom, dec_col, allowed_subtypes in resolved_rules:
                if dec_dom != dom_id and dec_dom != iss.module_id:
                    continue
                if dec_col is not None and dec_col != iss.column:
                    continue
                if allowed_subtypes is not None and iss_kind and iss_kind not in allowed_subtypes:
                    continue
                return True
            return False

        domain_titles = {
            "nulls": "Missing Values & Nulls",
            "duplicates": "Duplicates & Conflicts",
            "types": "Data Types & Normalization",
            "outliers": "Outliers & Extreme Values",
            "imbalance": "Class Distribution & Imbalance",
            "leakage": "Data Leakage & Proxies",
        }

        domain_summaries: Dict[str, DomainSummary] = {}
        unresolved_all: List[Issue] = []
        critical_blockers: List[str] = []
        total_found = 0
        total_resolved = 0

        # Score calculation parameters
        penalty = 0

        for dom_id, issues in all_detected.items():
            dom_total = len(issues)
            total_found += dom_total
            dom_resolved = 0
            dom_unresolved_issues = []
            findings = []

            has_critical = False
            has_warning = False

            for iss in issues:
                is_resolved = _is_issue_resolved(dom_id, iss)
                if is_resolved:
                    dom_resolved += 1
                    total_resolved += 1
                else:
                    dom_unresolved_issues.append(iss)
                    unresolved_all.append(iss)

                    iss_pen, iss_crit, iss_warn, blocker_msg = _classify_issue_penalty(
                        dom_id, iss, target_column
                    )
                    penalty += iss_pen
                    if iss_crit:
                        has_critical = True
                    if iss_warn:
                        has_warning = True
                    if blocker_msg:
                        critical_blockers.append(blocker_msg)

                findings.append(f"{iss.title} ({iss.severity.upper()})")

            # Determine domain status
            if has_critical:
                status = "CRITICAL"
            elif has_warning:
                status = "WARNING"
            elif any(iss.certainty == "certain" and iss.evidence.get("kind") != "id_like" for iss in dom_unresolved_issues):
                status = "WARNING"
            else:
                status = "CLEAN"

            domain_summaries[dom_id] = DomainSummary(
                domain_id=dom_id,
                domain_name=domain_titles.get(dom_id, dom_id),
                status=status,
                total_issues=dom_total,
                unresolved_issues=len(dom_unresolved_issues),
                resolved_issues=dom_resolved,
                findings=findings[:5],
            )

        # Compute raw CSV data quality score (with zero policy exemptions)
        raw_penalty = sum(
            _classify_issue_penalty(dom_id, iss, target_column)[0]
            for dom_id, iss_list in all_detected.items()
            for iss in iss_list
        )
        data_score = max(0, min(100, 100 - raw_penalty))

        # Compute overall quality score (0 to 100)
        overall_score = max(0, min(100, 100 - penalty))

        # Determine overall training readiness
        if len(critical_blockers) > 0:
            readiness = "BLOCKED_CRITICAL"
        elif any(ds.status == "WARNING" for ds in domain_summaries.values()) or overall_score < 75:
            readiness = "NEEDS_ATTENTION"
        else:
            readiness = "TRAINING_READY"

        # Determine Academic Letter Grade & Layman Clinical Status
        if readiness == "BLOCKED_CRITICAL":
            letter_grade = "F"
            layman_verdict = "QUARANTINED (CRITICAL CHEATING / INTEGRITY BLOCK)"
            layman_summary = "Cheating data or severe integrity failure detected. Model training is blocked to prevent production collapse."
        elif overall_score >= 95:
            letter_grade = "A+"
            layman_verdict = "PRISTINE (FULLY PRODUCTION CERTIFIED)"
            layman_summary = "Dataset exhibits pristine health with zero critical risks. Certified for high-stakes production deployment."
        elif overall_score >= 85:
            letter_grade = "A"
            layman_verdict = "HEALTHY (PRODUCTION READY)"
            layman_summary = "Dataset is clean, representative, and safe for machine learning model training."
        elif overall_score >= 75:
            letter_grade = "B"
            layman_verdict = "GOOD (STABLE WITH PRECAUTIONS)"
            layman_summary = "Minor statistical anomalies or missingness detected. Safe for training with standard precautions."
        elif overall_score >= 60:
            letter_grade = "C"
            layman_verdict = "FAIR (CLINICAL TREATMENT ADVISED)"
            layman_summary = "Notable data flaws (e.g. missing values or class skew). Treatment recipe recommended before training."
        elif overall_score >= 45:
            letter_grade = "D"
            layman_verdict = "POOR (HIGH DRIFT RISK)"
            layman_summary = "Significant data corruption detected. Models trained on this data will be unstable in production."
        else:
            letter_grade = "F"
            layman_verdict = "FAIL (SEVERELY CONTAMINATED)"
            layman_summary = "Severe data quality failure. Complete automated clinical remediation required before training."

        return QualityAssessment(
            overall_score=overall_score,
            readiness=readiness,
            domain_summaries=domain_summaries,
            critical_blockers=critical_blockers,
            unresolved_issues=unresolved_all,
            total_issues_found=total_found,
            total_issues_resolved=total_resolved,
            raw_issues=all_detected,
            letter_grade=letter_grade,
            layman_verdict=layman_verdict,
            layman_summary=layman_summary,
            data_score=data_score,
        )
