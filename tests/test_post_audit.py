from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from doctor.ai_consultant import AIConsultant
from doctor.base import Decision, DetectionContext
from doctor.evaluate import Preprocessor, evaluate_split
from doctor.export import export_standalone_script
from doctor.issues.leakage.detect import LeakageDetector
from doctor.loader import EmptyFileError, FileTooLargeError, NoDataRowsError, load_csv
from doctor.pipeline import RemediationPipeline
from doctor.simulator import ProductionStressSimulator
from doctor.split import SplitConfig, split_dataset
def binary(seed=42, rows=180):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 2))
    target = (features[:, 0] + 0.6 * rng.normal(size=rows) > 0).astype(int)
    return pd.DataFrame({"signal": features[:, 0], "noise": features[:, 1], "target": target})


def joint_proxy(seed=42, rows=600):
    rng = np.random.default_rng(seed)
    first, second = rng.integers(0, 2, size=(2, rows))
    target = np.bitwise_xor(first, second)
    return pd.DataFrame({"first": first, "second": second, "target": target})


@pytest.mark.parametrize("raw,expected", [(b"", EmptyFileError), (b"a,b\n", NoDataRowsError)])
def test_ING01_incomplete(raw, expected):
    with pytest.raises(expected):
        load_csv(raw)


@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "cp1252"])
def test_ING02_delimiter_encoding(delimiter, encoding):
    source = f"city{delimiter}n\ncaf\xe9{delimiter}3\n"
    frame, metadata = load_csv(source.encode(encoding))
    assert frame.to_dict("records") == [{"city": "caf\xe9", "n": 3}]
    assert metadata["delimiter"] == delimiter


def test_ING03_budget():
    with pytest.raises(FileTooLargeError):
        load_csv(b"x" * 101, max_size=100)


def test_ING04_ragged_row_is_rejected():
    from doctor.loader import MalformedCSVError
    with pytest.raises(MalformedCSVError):
        load_csv(b"a,b\n1,2,3\n4,5,6\n")


def test_CV01_fit_has_only_training_rows(monkeypatch):
    from sklearn.model_selection import StratifiedKFold
    split = split_dataset(binary(), "target")
    original = Preprocessor.fit_transform
    accesses = []

    def fit(self, frame, *args, **kwargs):
        accesses.append(set(frame.index))
        assert "target" not in frame
        assert frame["noise"].max() < 1e8
        return original(self, frame, *args, **kwargs)

    monkeypatch.setattr(Preprocessor, "fit_transform", fit)
    test = split.test_df.assign(noise=1e9)
    evaluate_split(split.train_df, test, "target", "classification", fast=True)
    train = split.train_df
    cv = StratifiedKFold(n_splits=len(accesses) - 1, shuffle=True, random_state=42)
    expected = [set(train.iloc[fit_idx].index) for fit_idx, _ in cv.split(train, train.target)]
    assert accesses == expected + [set(train.index)]


def test_CV02_group_holdout():
    df = binary().assign(group=np.repeat(np.arange(18), 10))
    split = split_dataset(df, "target", config=SplitConfig(group_column="group"))
    assert set(split.train_df.group).isdisjoint(split.test_df.group)


def test_CV03_temporal_holdout():
    df = binary().assign(when=pd.date_range("2024-01-01", periods=180))
    split = split_dataset(df, "target", config=SplitConfig(time_column="when"))
    assert split.train_df.when.max() < split.test_df.when.min()


def test_CV04_stress_label_encoder_only_fits_training(monkeypatch):
    from sklearn.preprocessing import LabelEncoder
    split = split_dataset(binary(), "target")
    train = split.train_df.assign(target=split.train_df.target.map({0: "no", 1: "yes"}))
    test = split.test_df.assign(target="heldout_only_label")
    original = LabelEncoder.fit
    accessed = []

    def fit(self, labels):
        accessed.extend(labels)
        return original(self, labels)

    monkeypatch.setattr(LabelEncoder, "fit", fit)
    try:
        ProductionStressSimulator()._fit_baseline_and_prep(train, test, "target")
    except ValueError:
        pass
    assert "heldout_only_label" not in accessed


def test_LEAK01_clone():
    frame = binary()
    frame["clone"] = frame.target
    found = LeakageDetector().detect(frame, DetectionContext(target_column="target", task_type="classification"))
    assert "clone" in {issue.column for issue in found}


def test_LEAK02_joint_xor_characterization():
    frame = joint_proxy()
    found = LeakageDetector().detect(frame, DetectionContext(target_column="target", task_type="classification"))
    # Identical observations can describe an admissible XOR rule or a post-outcome proxy.
    assert np.array_equal(frame["first"] ^ frame["second"], frame["target"])
    assert not ({issue.column for issue in found} & {"first", "second"})


def test_AI01_transport_failure_fallback(monkeypatch):
    def fail(*args, **kwargs):
        raise TimeoutError("mock timeout")

    monkeypatch.setattr("doctor.ai_consultant.urllib.request.urlopen", fail)
    consultant = AIConsultant()
    offline = consultant.consult(df=binary(), target_column="target")
    fallback = consultant.consult(df=binary(), target_column="target", provider="openai",
                                  api_key_override="dummy-audit-token")
    assert fallback.provider == offline.provider


def test_AI02_payload_contains_schema_and_slice_values():
    consultant = AIConsultant()
    error = SimpleNamespace(blind_spots=[
        SimpleNamespace(feature="segment", slice_value="fictional_customer_group", error_rate=0.8)
    ])
    context = consultant._build_context_summary(
        binary().rename(columns={"signal": "private_schema_marker"}), None, None, None, error, "target"
    )
    prompt = consultant._create_clinical_prompt(context)
    assert "private_schema_marker" in prompt
    assert "fictional_customer_group" in prompt


def test_EXP01_replay_keeps_separate_output_partitions(tmp_path):
    raw = binary()
    raw.to_csv(tmp_path / "dataset.csv", index=False)
    script = tmp_path / "reproduce.py"
    script.write_text(export_standalone_script(None), encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "test_clean.csv").exists()
    assert len(pd.read_csv(tmp_path / "train_clean.csv")) < len(raw)


def test_EXP02_median_transform_equivalence(tmp_path):
    train = pd.DataFrame({"x": [1.0, 3.0, 9.0, np.nan], "target": [0, 1, 0, 1]})
    pipeline = RemediationPipeline()
    pipeline.record_decision(Decision("nulls", "x", "median", {}, "user"), train)
    code = export_standalone_script(pipeline)
    scope = {}
    exec(compile(code, "<trusted local median replay>", "exec"), scope)
    pd.testing.assert_frame_equal(pipeline.transform(train), scope["clean_dataset"](train))




def test_CV05_sdk_attribution_remediation_is_fitted_after_validation_split(monkeypatch):
    from doctor.api import DatasetDoctor
    from doctor.issues.nulls.fix import NullFixer

    frame = binary()
    frame.loc[::4, "noise"] = np.nan
    doctor = DatasetDoctor.from_dataframe(frame, "target", "classification")
    train, _ = doctor.split()
    doctor.pipeline.record_decision(Decision("nulls", "noise", "median", {}, "user"), train)
    original = NullFixer.fit
    fit_rows = []

    def fit(self, data, decision):
        fit_rows.append(set(data.index))
        return original(self, data, decision)

    monkeypatch.setattr(NullFixer, "fit", fit)
    doctor.explain(n_repeats=1)
    assert len(fit_rows) == 1 and fit_rows[0] < set(train.index)


def test_API01_wrong_json_type_returns_client_error():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/api/ai-consultation", json=[])
    assert response.status_code in (400, 422)


def test_AI03_mock_invalid_json_falls_back(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self):
            return b"invalid JSON"

    monkeypatch.setattr("doctor.ai_consultant.urllib.request.urlopen", lambda *a, **kw: Response())
    consultant = AIConsultant()
    result = consultant.consult(df=binary(), target_column="target", provider="openai",
                                api_key_override="dummy-audit-token")
    assert result.provider == consultant.consult(df=binary(), target_column="target").provider


def test_LEAK03_identifier_named_id_is_checked_for_exact_clone():
    frame = binary()
    frame["id"] = frame.target
    found = LeakageDetector().detect(frame, DetectionContext(target_column="target"))
    assert "id" in {issue.column for issue in found}



@pytest.mark.parametrize("column", ["id", "ID", "patient_id", "customer_id", "index", "record_id", "other_key"])
@pytest.mark.parametrize("labels", [[0, 1], [False, True], ["no", "yes"], [0.25, 3.5]])
def test_named_clones_and_independent_ids(column, labels):
    frame = binary()
    frame["target"] = frame.target.map(dict(enumerate(labels)))
    if labels == ["no", "yes"]:
        frame["target"] = frame["target"].astype("category")
    frame[column] = frame.target
    frame["random_key"] = np.random.default_rng(14).permutation(len(frame))
    findings = LeakageDetector().detect(frame, DetectionContext(target_column="target"))
    assert any(issue.column == column and issue.evidence.get("subtype") == "target_copy" for issue in findings)
    assert not any(issue.column == "random_key" for issue in findings)


@pytest.mark.parametrize("separator", [",", ";", "\t"])
def test_csv_logical_records(separator):
    import csv
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.writer(stream, delimiter=separator, quoting=csv.QUOTE_ALL)
    writer.writerow(["region, name", "n"])
    writer.writerow([f'with{separator}a "quote"\nand a newline', "3"])
    frame, metadata = load_csv(stream.getvalue().encode())
    assert frame.iloc[0, 0] == f'with{separator}a "quote"\nand a newline'
    assert frame.columns.tolist() == ["region, name", "n"]
    assert metadata["delimiter"] == separator


@pytest.mark.parametrize("source", [b"a,a\n1,2", b"a,\n1,2", b"a,b\n1", b'a,b\n"bad,2'])
def test_csv_rejects_invalid_records_and_headers(source):
    from doctor.loader import MalformedCSVError

    with pytest.raises(MalformedCSVError):
        load_csv(source)


@pytest.mark.parametrize("mode", ["group", "time"])
def test_advisor_folds_are_structured(mode):
    from doctor.evaluate import advisor_validation_folds

    frame = binary().assign(entity=np.arange(180) // 10,
                            when=pd.date_range("2024", periods=18).repeat(10))
    ctx = DetectionContext(**({"group_column": "entity"} if mode == "group" else {"time_column": "when"}))
    folds = advisor_validation_folds(frame, "target", ctx, classification=True)
    for fit, validate in folds:
        if mode == "group":
            assert set(frame.iloc[fit].entity).isdisjoint(frame.iloc[validate].entity)
        else:
            assert frame.iloc[fit].when.max() < frame.iloc[validate].when.min()


@pytest.mark.parametrize("mode", ["group", "time"])
def test_null_advisor_preprocessing_follows_structured_folds(mode, monkeypatch):
    from doctor.evaluate import advisor_validation_folds
    from doctor.issues.nulls.advise import NullAdvisor

    frame = binary(rows=520).assign(entity=np.arange(520) // 20,
                                    when=pd.date_range("2024", periods=26).repeat(20))
    frame.loc[::5, "noise"] = np.nan
    column = "entity" if mode == "group" else "when"
    ctx = DetectionContext(task_type="classification", **{mode + "_column": column})
    expected = [set(frame.iloc[fit].index)
                for fit, _ in advisor_validation_folds(frame, "target", ctx, classification=True)]
    fitted = []
    original = Preprocessor.fit_transform

    def observe(self, data, *args, **kwargs):
        assert column not in data
        fitted.append(set(data.index))
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(Preprocessor, "fit_transform", observe)
    NullAdvisor()._measure_options(["median"], "noise", frame, "target", "classification", 42, ctx)
    assert fitted == expected


def test_experiment_replays_in_subprocess(tmp_path):
    import json
    import os
    from doctor.api import DatasetDoctor

    source = tmp_path / "dataset.csv"
    frame = binary()
    frame.loc[::6, "noise"] = np.nan
    frame.to_csv(source, index=False)
    sdk = DatasetDoctor.from_csv(source, target="target")
    train, _ = sdk.split()
    sdk.pipeline.record_decision(Decision("nulls", "noise", "median", {}, "user"), train)
    spec_path = tmp_path / "experiment.json"
    spec = sdk.export_experiment(spec_path, fast=True)
    destination = tmp_path / "replayed"
    subprocess.run([sys.executable, "-m", "doctor.export", str(spec_path), str(source), str(destination)],
                   cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
                   check=True, timeout=60)
    assert json.loads((destination / "evaluation.json").read_text()) == spec["expected"]
    test = pd.read_csv(destination / "test_clean.csv", index_col=0)
    assert test.index.tolist() == spec["test_positions"]
    pd.testing.assert_series_equal(test.target, sdk.test_df.target)


def test_sdk_exploration_and_final_access_history(monkeypatch):
    from doctor.api import DatasetDoctor

    sdk = DatasetDoctor.from_dataframe(binary(), "target", "classification")
    train, test = sdk.split()
    scored = []

    def observe(fit, held_out, **kwargs):
        scored.append((set(fit.index), set(held_out.index)))

    monkeypatch.setattr("doctor.api.evaluate_model", observe)
    sdk.evaluate(purpose="exploratory")
    sdk.evaluate(purpose="final")
    with pytest.raises(ValueError, match="unused outer holdout"):
        sdk.evaluate(purpose="final")
    with pytest.raises(ValueError, match="unused outer holdout"):
        sdk.evaluate()
    assert scored[0][0].isdisjoint(scored[0][1])
    assert scored[0][0] | scored[0][1] == set(train.index)
    assert scored[1] == (set(train.index), set(test.index))
    assert [event["outer_access"] for event in sdk.evaluation_history] == [False, True]


def test_declared_provenance_detects_unavailable_feature():
    from doctor.base import FeatureProvenance

    ctx = DetectionContext(target_column="target", feature_provenance={
        "noise": FeatureProvenance(generated_after_prediction=True),
        "signal": FeatureProvenance(available_at_prediction=True),
    })
    issues = LeakageDetector().detect(binary(), ctx)
    assert [(issue.column, issue.evidence["subtype"]) for issue in issues] == [("noise", "declared_provenance")]


def test_remote_consultation_minimizes_egress_and_rejects_unknown_feature(monkeypatch):
    import json
    payloads = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            report = {"clinical_impression": "Advisory", "patient_status": "STABLE",
                      "survival_forecast": "Unknown", "semantic_leakage_review": [
                          {"column": "made_up_feature", "risk_level": "HIGH", "rationale": "Unknown"}],
                      "fairness_bias_analysis": "Unknown", "prescriptions": [],
                      "discharge_letter_markdown": "Summary"}
            return json.dumps({"choices": [{"message": {"content": json.dumps(report)}}]}).encode()

    def provider(request, **kwargs):
        payloads.append(request.data)
        return Response()

    monkeypatch.setattr("doctor.ai_consultant.urllib.request.urlopen", provider)
    quality = SimpleNamespace(critical_blockers=["private_detector_value"],
                              domain_summaries={}, overall_score=60, readiness="REVIEW")
    slices = SimpleNamespace(blind_spots=[
        SimpleNamespace(feature="segment", slice_value="private_slice_label", error_rate=0.5)
    ])
    report = AIConsultant().consult(df=binary(), quality_assessment=quality, error_profile=slices,
                                   provider="openai", api_key_override="test-token")
    assert len(payloads) == 1
    assert b"private_slice_label" not in payloads[0]
    assert b"private_detector_value" not in payloads[0]
    assert b"signal" in payloads[0]
    assert report.provider.startswith("Built-In")


@pytest.mark.parametrize("unseen", [2, "heldout"])
def test_stress_rejects_unseen_target_classes(unseen):
    split = split_dataset(binary(), "target")
    train, test = split.train_df, split.test_df
    if isinstance(unseen, str):
        train = train.assign(target=train.target.map({0: "no", 1: "yes"}))
    with pytest.raises(ValueError, match="classes absent from training"):
        ProductionStressSimulator()._fit_baseline_and_prep(train, test.assign(target=unseen), "target")


def test_stress_preprocessor_fits_without_holdout_categories(monkeypatch):
    split = split_dataset(binary(), "target")
    train = split.train_df.assign(category="train_only")
    test = split.test_df.assign(category="heldout_only")
    original = Preprocessor.fit_transform
    fit_rows = []

    def observe(self, frame, *args, **kwargs):
        fit_rows.append(set(frame.index))
        assert frame.category.eq("train_only").all()
        return original(self, frame, *args, **kwargs)

    monkeypatch.setattr(Preprocessor, "fit_transform", observe)
    ProductionStressSimulator()._fit_baseline_and_prep(train, test, "target")
    assert fit_rows == [set(train.index)]
