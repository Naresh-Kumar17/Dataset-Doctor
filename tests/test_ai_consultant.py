"""
Unit tests for AI Diagnostic Consultant & Second Opinion Agent.
"""
from pathlib import Path
import pandas as pd
import pytest

from doctor.ai_consultant import AIConsultant, AIConsultationReport
from doctor.quality import DataQualityAssessor
from doctor.profile import profile_dataframe


@pytest.fixture
def leakage_df():
    csv_p = Path(__file__).resolve().parent.parent / "data" / "planted" / "leakage.csv"
    return pd.read_csv(csv_p)


@pytest.fixture
def clean_df():
    csv_p = Path(__file__).resolve().parent.parent / "data" / "planted" / "clean_control.csv"
    return pd.read_csv(csv_p)


def test_ai_consultant_report_dataclass():
    report = AIConsultationReport(
        clinical_impression="Test impression",
        patient_status="GUARDED",
        survival_forecast="Moderate risk",
        semantic_leakage_review=[{"column": "leak", "risk_level": "HIGH", "rationale": "test"}],
        fairness_bias_analysis="Balanced",
        prescriptions=["Drop leak"],
        discharge_letter_markdown="# Medical Summary",
        provider="Offline Expert",
    )
    d = report.to_dict()
    assert d["patient_status"] == "GUARDED"
    assert len(d["semantic_leakage_review"]) == 1
    assert "Medical Summary" in d["discharge_letter_markdown"]
    assert "timestamp" in d


def test_ai_consultant_offline_leakage_dataset(leakage_df):
    assessor = DataQualityAssessor()
    quality = assessor.assess(leakage_df, target_column="target", task_type="classification")
    profile = profile_dataframe(leakage_df)

    consultant = AIConsultant()
    report = consultant.consult(
        df=leakage_df,
        profile=profile,
        quality_assessment=quality,
        target_column="target",
        provider="offline",
    )

    assert report.patient_status in ("CRITICAL", "GUARDED")
    assert report.provider == "Built-In Expert Diagnostic Synthesizer (Offline)"
    assert len(report.prescriptions) > 0
    assert "CLINICAL CONSULTATION & DISCHARGE SUMMARY" in report.discharge_letter_markdown

    # Verify semantic leakage detection caught suspicious columns
    flagged_cols = [r["column"] for r in report.semantic_leakage_review]
    assert any("target" in col for col in flagged_cols)
    assert any("payout" in col or "copy" in col for col in flagged_cols)


def test_ai_consultant_offline_clean_dataset(clean_df):
    assessor = DataQualityAssessor()
    quality = assessor.assess(clean_df, target_column="target", task_type="classification")
    profile = profile_dataframe(clean_df)

    consultant = AIConsultant()
    report = consultant.consult(
        df=clean_df,
        profile=profile,
        quality_assessment=quality,
        target_column="target",
        provider="offline",
    )

    assert report.survival_forecast.startswith("Heuristic assessment")
    assert "%" not in report.survival_forecast
    assert report.patient_status in ("STABLE", "EXCELLENT")
    assert "CLINICAL CONSULTATION" in report.discharge_letter_markdown


def test_ai_consultant_fallback_on_invalid_key(clean_df, monkeypatch, caplog):
    """Provider failures fall back locally without logging provider details."""
    def fail_request(*args, **kwargs):
        raise OSError("sensitive-provider-detail")

    monkeypatch.setattr("urllib.request.urlopen", fail_request)
    consultant = AIConsultant()
    report = consultant.consult(
        df=clean_df,
        target_column="target",
        provider="gemini",
        api_key_override="invalid-test-key",
    )
    # Must not raise an unhandled exception; must gracefully return offline report
    assert report is not None
    assert report.provider == "Built-In Expert Diagnostic Synthesizer (Offline)"
    assert 'sensitive-provider-detail' not in caplog.text


def test_missing_assessment_stays_unassessed_and_offline(monkeypatch):
    def unexpected_provider(*args, **kwargs):
        pytest.fail("Default consultation attempted an external provider")

    monkeypatch.setattr(AIConsultant, "_consult_gemini", unexpected_provider)
    report = AIConsultant(gemini_api_key="fixture").consult()
    assert report.patient_status == "UNASSESSED"
    assert "100/100" not in report.discharge_letter_markdown
