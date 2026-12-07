"""Research subcommand against the durable local SDK."""
import json
import os
from pathlib import Path
import sqlite3
import sys

from doctor.loader import LoaderError, load_csv
from doctor.research import ResearchStore, replay_research
from doctor.research_evaluation import ResearchConfig


def add_parser(parent):
    parser = parent.add_parser("research", help="Run or replay a local research experiment")
    parser.add_argument("--database", type=Path, default=Path("experiments/research.sqlite3"))
    actions = parser.add_subparsers(dest="research_action", required=True)
    create = actions.add_parser("create")
    create.add_argument("dataset")
    create.add_argument("--target", required=True)
    create.add_argument("--task", required=True, choices=["classification", "regression"])
    create.add_argument("--seed", type=int, default=42)
    create.add_argument("--selector", choices=["max_mean", "guarded"], default="max_mean")
    create.add_argument("--exclude", action="append", default=[])
    split = create.add_mutually_exclusive_group()
    split.add_argument("--group")
    split.add_argument("--time")
    for name in ("status", "explore", "freeze", "evaluate", "invalidate", "export"):
        cmd = actions.add_parser(name)
        cmd.add_argument("experiment")
        if name in ("explore", "freeze", "evaluate"):
            cmd.add_argument("dataset", nargs="?" if name == "evaluate" else None)
        if name == "export":
            cmd.add_argument("output", type=Path)
    replay = actions.add_parser("replay")
    replay.add_argument("dataset")
    replay.add_argument("manifest", type=Path)


def run(args):
    action = args.research_action
    try:
        if action == "replay":
            raw, _ = load_csv(args.dataset)
            answer = replay_research(raw, json.loads(args.manifest.read_text(encoding="utf-8")))
        else:
            store = ResearchStore(args.database)
            if action == "create":
                frame, _ = load_csv(args.dataset)
                answer = store.create(frame, ResearchConfig(args.target, args.task, args.seed, args.group, args.time,
                                                            excluded_features=tuple(args.exclude), selector=args.selector))
            else:
                credential = os.environ.get("DATASET_DOCTOR_EXPERIMENT_TOKEN", "")
                if not credential:
                    raise ValueError("Set DATASET_DOCTOR_EXPERIMENT_TOKEN to the experiment capability.")
                if action in ("explore", "freeze", "evaluate"):
                    dataset = args.dataset
                    cached = action == "evaluate" and store.status(args.experiment, credential)["state"] == "FINAL_EVALUATED"
                    if not dataset and not cached:
                        raise ValueError("Supply the original dataset for this operation.")
                    frame = load_csv(dataset)[0] if not cached else None
                    operation = {"explore": store.explore, "freeze": store.freeze, "evaluate": store.evaluate}[action]
                    answer = operation(args.experiment, credential, frame)
                elif action == "export":
                    answer = store.export(args.experiment, credential)
                    with args.output.open("x", encoding="utf-8") as output:
                        json.dump(answer, output, indent=2, allow_nan=False)
                    answer = {"exported": str(args.output)}
                else:
                    answer = (store.status if action == "status" else store.invalidate)(args.experiment, credential)
        print(json.dumps(answer, indent=2, allow_nan=False))
        return 0
    except (LoaderError, ValueError, OSError, sqlite3.Error) as exc:
        print(f"Research experiment error: {exc}", file=sys.stderr)
        return 1
