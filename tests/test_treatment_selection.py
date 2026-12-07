from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from doctor.research import ResearchStore, replay_research
from doctor.research_evaluation import ResearchConfig, prepare_input, select_policy, split_input
from doctor.treatment_selection import guarded_choice


def row(policy, scores, depth=4):
    return {"policy": policy, "depth": depth, "scores": scores, "mean": sum(scores) / len(scores)}


def test_guard_abstains_on_inconsistent_or_inconsequential_gain():
    baseline = row("native", [0.6] * 5)
    small = row("conventional", [0.61] * 5)
    unstable = row("doctor", [0.76, 0.76, 0.76, 0.5, 0.5])
    chosen, evidence = guarded_choice([baseline, small, unstable], "classification")
    assert chosen == baseline
    assert evidence["abstained"]
    assert evidence["practical_margin"] == 0.02


def test_guard_selects_stable_gain_and_prefers_simpler_tie():
    baseline = row("conventional", [-100] * 5)
    treatment = row("fixed", [-96] * 5)
    chosen, evidence = guarded_choice([baseline, row("doctor", [-96] * 5), treatment], "regression")
    assert chosen == treatment
    assert not evidence["abstained"]
    assert evidence["practical_margin"] == 2


def test_guarded_selection_is_development_only_and_replays(tmp_path):
    rng = np.random.default_rng(191)
    x, z = rng.normal(size=(2, 90))
    data = pd.DataFrame({"signal": x, "context": z, "target": (x+z > 0).astype(int)})
    data.loc[::7, "signal"] = np.nan
    config = ResearchConfig("target", "classification", policies=("native", "conventional"), selector="guarded")
    part = split_input(data, config)
    poisoned = data.copy()
    poisoned.loc[part.test_indices, "context"] = 1e12
    store = ResearchStore(tmp_path / "test.sqlite3")
    handle = store.create(data, config)
    second = store.create(poisoned, config)
    ids = (handle["experiment"], handle["credential"])
    ids_alt = (second["experiment"], second["credential"])
    first = store.freeze(*ids, data)
    assert first == store.freeze(*ids_alt, poisoned)
    assert "selection_evidence" in first
    selection = select_policy(part.train_df, config)
    for step in selection["trace"]:
        assert set(step["rows"]).isdisjoint(part.test_indices)
    result = store.evaluate(*ids, data)
    assert replay_research(data, store.export(*ids)) == result
    with pytest.raises(ValueError, match="linear estimator"):
        prepare_input(data, replace(config, estimator="linear"))


def test_legacy_defaults_serialize_without_new_keys():
    config = ResearchConfig("target", "regression")
    assert "selector" not in config.to_dict()
    assert "estimator" not in config.to_dict()
