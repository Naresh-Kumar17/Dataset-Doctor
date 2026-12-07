"""Create or independently replay deterministic Research Mode fixtures."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from doctor.loader import load_csv
from doctor.research import ResearchStore, replay_research
from doctor.research_evaluation import ResearchConfig


def run(action, workspace):
    for kind in ("random", "group", "time"):
        csv_path = workspace / f"{kind}.csv"
        manifest_path = workspace / f"{kind}.json"
        if action == "capture":
            rng = np.random.default_rng(17)
            values = rng.normal(size=144)
            frame = pd.DataFrame({"signal": values, "noise": rng.normal(size=144),
                                  "target": np.arange(144) % 2})
            config = {"policies": ("native", "doctor")}
            if kind == "group":
                frame["entity"] = np.arange(144) // 12
                config["group"] = "entity"
            if kind == "time":
                frame["timestamp"] = pd.date_range("2024", periods=12).repeat(12)
                config["time"] = "timestamp"
            frame.loc[::7, "noise"] = np.nan
            frame.to_csv(csv_path, index=False)
            frame, _ = load_csv(str(csv_path))
            store = ResearchStore(workspace / f"{kind}.sqlite3")
            created = store.create(frame, ResearchConfig("target", "classification", **config))
            handle = (created["experiment"], created["credential"])
            store.freeze(*handle, frame)
            store.evaluate(*handle, frame)
            manifest_path.write_text(json.dumps(store.export(*handle)), encoding="utf-8")
        else:
            frame, _ = load_csv(str(csv_path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            report = replay_research(frame, manifest)
            print(json.dumps({"mode": kind, "score": report["score"], "fit": report["fitted_sha256"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "replay"])
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=True)
    run(args.action, args.workspace)
