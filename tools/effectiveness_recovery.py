"""Characterize rollback after final scoring is interrupted before publication."""
import json
import os
from pathlib import Path
import subprocess
import sys

from doctor.loader import load_csv
from doctor.research import ResearchError, ResearchStore
from doctor.research_evaluation import ResearchConfig


def run(dataset, database):
    frame, _ = load_csv(dataset)
    store = ResearchStore(database)
    if os.getenv("EFFECTIVENESS_CRASH_TOKEN"):
        from doctor import research
        score = research._score_frozen

        def interrupted(*args):
            score(*args)
            os._exit(71)

        research._score_frozen = interrupted
        store.evaluate(os.environ["EFFECTIVENESS_CRASH_ID"], os.environ["EFFECTIVENESS_CRASH_TOKEN"], frame)
        raise AssertionError("Crash injection did not run.")
    handle = store.create(frame, ResearchConfig("target", "classification", policies=("native", "conventional"),
                                                selector="guarded"))
    identifier, secret = handle["experiment"], handle["credential"]
    store.freeze(identifier, secret, frame)
    child = subprocess.run([sys.executable, "-m", "tools.effectiveness_recovery", dataset, database],
                           env={**os.environ, "EFFECTIVENESS_CRASH_ID": identifier,
                                "EFFECTIVENESS_CRASH_TOKEN": secret}, timeout=60, check=False)
    assert child.returncode == 71
    reopened = ResearchStore(database)
    previous = reopened.status(identifier, secret)
    assert previous["state"] == "CONFIGURATION_FROZEN" and not previous["eligible"]
    attempt = previous["history"][-1]
    assert attempt["action"] == "final_scoring_started"
    try:
        reopened.evaluate(identifier, secret, frame)
    except ResearchError as exc:
        assert "already reserved" in str(exc)
    else:
        raise AssertionError("An interrupted attempt must not be re-scored.")
    reopened.invalidate(identifier, secret)
    recovered = reopened.status(identifier, secret)
    assert recovered["state"] == "INVALIDATED"
    assert any(event["action"] == "final_scoring_aborted" and event["attempt_id"] == attempt["attempt_id"]
               for event in recovered["history"])
    print(json.dumps({"injected_exit": 71, "published_before_exit": False, "recovered": recovered["state"],
                      "interrupted_attempt_in_audit_history": True}))


if __name__ == "__main__":
    run(str(Path(sys.argv[1])), str(Path(sys.argv[2])))
