from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest

from doctor.research import ExperimentNotFound, ResearchError, ResearchStore, replay_research
from doctor.research_evaluation import ResearchConfig, fit_and_score, select_policy, split_input


def fixture():
    rng = np.random.default_rng(491)
    signal = rng.normal(size=96)
    return pd.DataFrame({"signal": signal, "noise": rng.normal(size=96),
                         "category": np.where(signal > 0, "high", "low"), "target": (signal > 0).astype(int)})


def test_persistent_lifecycle_concurrent_export_and_replay(tmp_path):
    frame = fixture()
    db = tmp_path / "research.sqlite3"
    store = ResearchStore(db)
    config = ResearchConfig("target", "classification", policies=("native", "doctor"))
    handle = store.create(frame, config)
    experiment, token = handle["experiment"], handle["credential"]
    competing = store.create(frame, config)
    with pytest.raises(ExperimentNotFound):
        store.status(experiment, competing["credential"])
    with pytest.raises(ResearchError, match="frozen"):
        store.evaluate(experiment, token, frame)
    assert store.explore(experiment, token, frame)["state"] == "EXPLORING"
    store.freeze(experiment, token, frame)
    with pytest.raises(ResearchError, match="development"):
        store.freeze(experiment, token, frame)
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(lambda _: ResearchStore(db).evaluate(experiment, token, frame), range(2)))
    assert runs[0] == runs[1]
    reopened = ResearchStore(db)
    manifest = reopened.export(experiment, token)
    assert reopened.evaluate(experiment, token, None) == runs[0]
    assert replay_research(frame, json.loads(json.dumps(manifest))) == runs[0]
    history = [item["action"] for item in manifest["history"]]
    assert history.count("final_scoring") == 1
    assert history[:3] == ["create", "partition", "development_diagnosis"]
    with pytest.raises(ResearchError, match="already exposed"):
        reopened.create(frame, config)
    assert not reopened.status(competing["experiment"], competing["credential"])["eligible"]
    damaged = deepcopy(manifest)
    damaged["outer_test"][0] = damaged["outer_train"][0]
    with pytest.raises(ResearchError, match="partitions differ"):
        replay_research(frame, damaged)
    with pytest.raises(ResearchError, match="fingerprint"):
        replay_research(frame.assign(noise=9), manifest)
    damaged = deepcopy(manifest)
    del damaged["selection"]
    with pytest.raises(ResearchError, match="Malformed"):
        replay_research(frame, damaged)


def test_declared_inspection_invalidates_across_restarts(tmp_path):
    db = tmp_path / "research.sqlite3"
    store = ResearchStore(db)
    frame = fixture()
    config = ResearchConfig("target", "classification")
    handle = store.create(frame, config)
    identifier, credential = handle["experiment"], handle["credential"]
    store.invalidate(identifier, credential)
    restarted = ResearchStore(db)
    assert restarted.status(identifier, credential)["state"] == "INVALIDATED"
    with pytest.raises(ResearchError, match="eligible"):
        restarted.freeze(identifier, credential, frame)
    with pytest.raises(ResearchError, match="completed"):
        restarted.export(identifier, credential)


def test_real_fit_and_diagnosis_row_access_and_poisoned_outer(monkeypatch):
    from sklearn.compose import ColumnTransformer
    from doctor.issues.nulls.detect import NullDetector

    data = fixture()
    config = ResearchConfig("target", "classification", policies=("native", "doctor"))
    split = split_input(data, config)
    development = split.train_df
    held_out = split.test_df
    poisoned = held_out.assign(signal=1e12, noise=np.nan, category="heldout_only")

    fitted, diagnosed = [], []
    fit_transform, detect = ColumnTransformer.fit_transform, NullDetector.detect

    def spy_fit(self, frame, *args, **kwargs):
        fitted.append(set(frame.index))
        assert "heldout_only" not in frame.category.values
        assert frame.signal.dropna().lt(1e11).all()
        return fit_transform(self, frame, *args, **kwargs)

    def spy_diagnosis(self, frame, *args, **kwargs):
        diagnosed.append(set(frame.index))
        return detect(self, frame, *args, **kwargs)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", spy_fit)
    monkeypatch.setattr(NullDetector, "detect", spy_diagnosis)
    selection = select_policy(development, config)
    alternate = pd.concat([development, poisoned]).sort_index()
    assert select_policy(alternate.loc[development.index], config) == selection
    authorized = [set(fold["fit"]) for fold in selection["folds"]]
    assert fitted and diagnosed
    assert all(rows in authorized and rows.isdisjoint(held_out.index) for rows in fitted + diagnosed)
    actual = [fit_and_score(development, test, config, "doctor", 4, [], phase="final")
              for test in (held_out, poisoned)]
    assert actual[0]["fitted_sha256"] == actual[1]["fitted_sha256"]
    assert len(actual[1]["predictions"]) == len(held_out)
    with pytest.raises(ValueError, match="class absent"):
        fit_and_score(development, poisoned.assign(target=9), config, "doctor", 4, [], phase="final")


@pytest.mark.parametrize("kind", ["group", "time"])
def test_structured_inner_and_outer_partitions(kind):
    frame = fixture().assign(entity=np.arange(96) // 8,
                             timestamp=pd.date_range("2024-01", periods=12).repeat(8))
    if kind == "group":
        frame = frame.drop(columns="timestamp")
        column = "entity"
    else:
        frame = frame.drop(columns="entity")
        column = "timestamp"
    config = ResearchConfig("target", "classification", policies=("native",), **{kind: column})
    split = split_input(frame, config)
    selection = select_policy(split.train_df, config)
    choices = [(split.train_indices, split.test_indices)]
    choices.extend((fold["fit"], fold["validation"]) for fold in selection["folds"])
    for fit, validate in choices:
        if kind == "group":
            assert set(frame.loc[fit, column]).isdisjoint(frame.loc[validate, column])
        else:
            assert frame.loc[fit, column].max() < frame.loc[validate, column].min()


def test_duplicate_observations_crossing_holdout_are_rejected():
    frame = fixture()
    config = ResearchConfig("target", "classification")
    split = split_input(frame, config)
    label = frame.loc[split.train_indices[0], "target"]
    destination = next(i for i in split.test_indices if frame.loc[i, "target"] == label)
    frame.loc[destination] = frame.loc[split.train_indices[0]]
    with pytest.raises(ValueError, match="Identical feature records"):
        split_input(frame, config)


def test_local_web_capability_and_cli_interoperate(tmp_path, monkeypatch, capsys):
    from fastapi.testclient import TestClient
    from app.main import app
    from doctor.cli import main

    db = tmp_path / "research.sqlite3"
    monkeypatch.setenv("DATASET_DOCTOR_RESEARCH_WEB", "1")
    monkeypatch.setenv("DATASET_DOCTOR_RESEARCH_DB", str(db))
    raw = fixture().to_csv(index=False).encode()
    with TestClient(app, client=("127.0.0.1", 45001)) as browser:
        response = browser.post("/research/experiments", data={"target": "target", "task": "classification"},
                                files={"file": ("sample.csv", BytesIO(raw), "text/csv")})
        assert response.status_code == 201, response.text
        record = response.json()
        assert browser.get(f"/research/experiments/{record['experiment']}").status_code == 404
    monkeypatch.setenv("DATASET_DOCTOR_EXPERIMENT_TOKEN", record["credential"])
    assert main(["research", "--database", str(db), "status", record["experiment"]]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "PARTITIONED"


def test_unseen_holdout_class_consumes_eligibility(tmp_path):
    frame = fixture().assign(entity=np.arange(96) // 8)
    config = ResearchConfig("target", "classification", group="entity", policies=("native",))
    partition = split_input(frame, config)
    frame.loc[partition.test_indices[0], "target"] = 7
    store = ResearchStore(tmp_path / "research.sqlite3")
    handle = store.create(frame, config)
    args = (handle["experiment"], handle["credential"])
    store.freeze(*args, frame)
    with pytest.raises(ResearchError, match="class absent"):
        store.evaluate(*args, frame)
    status = ResearchStore(store.path).status(*args)
    assert status["state"] == "INVALIDATED"
    assert status["history"][-1]["action"] == "final_scoring_failed"
    with pytest.raises(ResearchError, match="eligible holdout"):
        store.evaluate(*args, frame)


def test_declared_future_feature_is_reported_and_excluded():
    from doctor.base import DetectionContext, FeatureProvenance
    from doctor.issues.leakage.detect import LeakageDetector

    frame = fixture().assign(post_event=lambda data: data.target)
    provenance = FeatureProvenance(collection_timestamp="2024-03-01", prediction_timestamp="2024-02-01")
    context = DetectionContext(target_column="target", structural_leakage_only=True,
                               feature_provenance={"post_event": provenance})
    findings = LeakageDetector().detect(frame, context)
    assert any(issue.column == "post_event" and issue.evidence["basis"] == "declared_provenance"
               for issue in findings)
    config = ResearchConfig("target", "classification", excluded_features=("post_event",))
    split = split_input(frame, config)
    outcome = fit_and_score(split.train_df, split.test_df, config, "native", 4, [], phase="final")
    assert all("post_event" not in name for name in outcome["features"])


def test_web_research_scope_and_request_limits(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app, client=("127.0.0.1", 45003)) as local:
        monkeypatch.delenv("DATASET_DOCTOR_RESEARCH_WEB", raising=False)
        assert local.get("/research/").status_code == 404
        monkeypatch.setenv("DATASET_DOCTOR_RESEARCH_WEB", "1")
        response = local.get("/research/")
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        oversized = local.post("/research/experiments", headers={"content-length": "99999999"})
        assert oversized.status_code == 413
    with TestClient(app, client=("192.0.2.100", 45004)) as remote:
        assert remote.get("/research/").status_code == 404


def test_legacy_web_upload_invalidates_existing_research_holdout(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    from doctor.loader import load_csv

    db = tmp_path / "research.sqlite3"
    monkeypatch.setenv("DATASET_DOCTOR_RESEARCH_WEB", "1")
    monkeypatch.setenv("DATASET_DOCTOR_RESEARCH_DB", str(db))
    raw = fixture().to_csv(index=False).encode()
    frame = load_csv(raw)[0]
    store = ResearchStore(db)
    config = ResearchConfig("target", "classification")
    created = store.create(frame, config)
    with TestClient(app, client=("127.0.0.1", 45005)) as client:
        response = client.post("/upload", files={"file": ("sample.csv", raw, "text/csv")},
                               follow_redirects=False)
        assert response.status_code == 303
    status = store.status(created["experiment"], created["credential"])
    assert status["state"] == "INVALIDATED"
    assert status["history"][-1]["action"] == "full_dataset_exploratory_access"
    with pytest.raises(ResearchError, match="already exposed"):
        store.create(frame, config)
