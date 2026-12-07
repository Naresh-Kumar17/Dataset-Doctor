from pathlib import Path
import subprocess
import sys

import pytest

from doctor.research import ResearchError, ResearchStore
from doctor.research_evaluation import ResearchConfig

from sklearn.datasets import make_classification
import pandas as pd


def test_process_exit_reservation_survives_restart(tmp_path):
    values, labels = make_classification(n_samples=90, n_features=4, random_state=71)
    frame = pd.DataFrame(values, columns=list("abcd")).assign(target=labels)
    # Use the parser's output in both processes to preserve its exact fingerprint.
    path = tmp_path / "source.csv"
    frame.to_csv(path, index=False)
    from doctor.loader import load_csv
    frame = load_csv(str(path))[0]
    database = tmp_path / "research.sqlite3"
    store = ResearchStore(database)
    created = store.create(frame, ResearchConfig("target", "classification", policies=("native",)))
    key = created["experiment"], created["credential"]
    store.freeze(*key, frame)
    child = """
import os, sys
from doctor import research
from doctor.loader import load_csv
def die_after_scoring(*args):
    original(*args)
    os._exit(71)
original = research._score_frozen
research._score_frozen = die_after_scoring
research.ResearchStore(sys.argv[1]).evaluate(sys.argv[3], sys.argv[4], load_csv(sys.argv[2])[0])
"""
    proc = subprocess.run([sys.executable, "-c", child, str(database), str(path), *key],
                          cwd=Path(__file__).resolve().parents[1], timeout=60)
    assert proc.returncode == 71
    restarted = ResearchStore(database)
    status = restarted.status(*key)
    started = status["history"][-1]
    assert started["action"] == "final_scoring_started" and started["attempt_id"]
    assert not status["eligible"]
    with pytest.raises(ResearchError, match="already reserved"):
        restarted.evaluate(*key, frame)
    with pytest.raises(ResearchError, match="completed"):
        restarted.export(*key)
    restarted.invalidate(*key)
    events = restarted.status(*key)["history"]
    aborted = next(event for event in events if event["action"] == "final_scoring_aborted")
    assert aborted["attempt_id"] == started["attempt_id"]
    with pytest.raises(ResearchError, match="already exposed"):
        restarted.create(frame, ResearchConfig("target", "classification", seed=9))
