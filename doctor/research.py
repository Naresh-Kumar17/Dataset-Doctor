"""Persistent local research experiments shared by SDK, CLI and web."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import secrets
import sqlite3
from time import monotonic, sleep
import uuid

from doctor.research_evaluation import ResearchConfig, fit_and_score, prepare_input, select_policy, split_input

FORMAT = "dataset-doctor-research-v1"


class ResearchError(ValueError):
    """An invalid experiment state, input or configuration."""


class ExperimentNotFound(ResearchError):
    """Missing experiment or invalid experiment capability."""


def _digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def dataset_fingerprint(frame):
    csv_hash = _digest(frame.to_csv(index=True, lineterminator="\n"))
    return _digest(json.dumps([str(dtype) for dtype in frame.dtypes]) + csv_hash)


def runtime_versions():
    return {"python": platform.python_version(), **{
        package: version(package)
        for package in ("numpy", "pandas", "scikit-learn", "scipy", "imbalanced-learn", "chardet", "joblib", "threadpoolctl")
    }}


def _config(record):
    return ResearchConfig(**record["config"])


def _verify_input(frame, record):
    frame = prepare_input(frame, _config(record))
    if dataset_fingerprint(frame) != record["fingerprint"]:
        raise ResearchError("Dataset fingerprint differs from the partitioned input.")
    return frame


class ResearchStore:
    """SQLite-backed capabilities and serialized state changes for a local deployment."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, owner_hash TEXT NOT NULL, record TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    sequence INTEGER PRIMARY KEY, experiment TEXT NOT NULL, event TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exposed_datasets (
                    fingerprint TEXT PRIMARY KEY, experiment TEXT NOT NULL
                );
            """)

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _load(db, experiment, credential):
        row = db.execute("SELECT owner_hash, record FROM experiments WHERE id = ?", (experiment,)).fetchone()
        if row is None or not secrets.compare_digest(row[0], _digest(credential)):
            raise ExperimentNotFound("Experiment not found.")
        return json.loads(row[1])

    @staticmethod
    def _save(db, experiment, record):
        db.execute("UPDATE experiments SET record = ? WHERE id = ?", (json.dumps(record, allow_nan=False), experiment))

    @staticmethod
    def _event(db, experiment, action, state, **details):
        event = {"at": datetime.now(timezone.utc).isoformat(), "action": action, "state": state, **details}
        db.execute("INSERT INTO audit_events(experiment, event) VALUES (?, ?)", (experiment, json.dumps(event)))

    @staticmethod
    def _history(db, experiment):
        return [json.loads(row[0]) for row in db.execute(
            "SELECT event FROM audit_events WHERE experiment = ? ORDER BY sequence", (experiment,)
        )]

    @staticmethod
    def _was_exposed(db, record):
        return db.execute("SELECT 1 FROM exposed_datasets WHERE fingerprint = ?",
                          (record["fingerprint"],)).fetchone() is not None

    @staticmethod
    def _consume(db, experiment, record):
        db.execute("INSERT OR IGNORE INTO exposed_datasets VALUES (?, ?)", (record["fingerprint"], experiment))

    def _abort_pending(self, db, experiment, record):
        attempt = record.pop("pending_final_attempt", None)
        if attempt:
            self._event(db, experiment, "final_scoring_aborted", "INVALIDATED", attempt_id=attempt)

    def record_exploratory_access(self, frame):
        """Mark a full-data view in another cooperating surface as exposed."""
        fingerprint = dataset_fingerprint(frame.reset_index(drop=True))
        with self._transaction() as db:
            self._consume(db, "exploratory_workspace", {"fingerprint": fingerprint})
            matches = db.execute(
                "SELECT id, record FROM experiments WHERE json_extract(record, '$.fingerprint') = ?",
                (fingerprint,),
            ).fetchall()
            for experiment, payload in matches:
                record = json.loads(payload)
                if record["state"] in {"PARTITIONED", "EXPLORING", "CONFIGURATION_FROZEN"}:
                    record["state"] = "INVALIDATED"
                    self._abort_pending(db, experiment, record)
                    self._save(db, experiment, record)
                    self._event(db, experiment, "full_dataset_exploratory_access", "INVALIDATED")

    def create(self, frame, config: ResearchConfig):
        frame = prepare_input(frame, config)
        split = split_input(frame, config)
        experiment, credential = uuid.uuid4().hex, secrets.token_urlsafe(32)
        record = {"state": "PARTITIONED", "config": config.to_dict(), "fingerprint": dataset_fingerprint(frame),
                  "outer_train": split.train_indices, "outer_test": split.test_indices,
                  "runtime": runtime_versions()}
        with self._transaction() as db:
            if self._was_exposed(db, record):
                raise ResearchError("This dataset was already exposed in this store. Use a fresh confirmatory dataset.")
            db.execute("INSERT INTO experiments VALUES (?, ?, ?)",
                       (experiment, _digest(credential), json.dumps(record)))
            self._event(db, experiment, "create", "CREATED", configuration=record["config"])
            self._event(db, experiment, "partition", record["state"], fingerprint=record["fingerprint"],
                        train_rows=len(split.train_indices), test_rows=len(split.test_indices))
        return {"experiment": experiment, "credential": credential, "state": record["state"]}

    def status(self, experiment, credential):
        with self._transaction() as db:
            record = self._load(db, experiment, credential)
            return {"state": record["state"], "eligible": (
                record["state"] in {"PARTITIONED", "EXPLORING", "CONFIGURATION_FROZEN"}
                and not self._was_exposed(db, record)
            ), "config": record["config"], "history": self._history(db, experiment)}

    def freeze(self, experiment, credential, frame):
        with self._transaction() as db:
            record = self._load(db, experiment, credential)
            if record["state"] not in {"PARTITIONED", "EXPLORING"} or self._was_exposed(db, record):
                raise ResearchError("Freezing requires an eligible experiment in development.")
            frame = _verify_input(frame, record)
            if record["runtime"] != runtime_versions():
                raise ResearchError("Use the environment recorded during experiment creation.")
            selection = select_policy(frame.iloc[record["outer_train"]], _config(record))
            record.update(state="CONFIGURATION_FROZEN", selection=selection)
            self._save(db, experiment, record)
            self._event(db, experiment, "freeze", record["state"], chosen=selection["chosen"])
            summary = {"state": record["state"], "chosen": selection["chosen"], "candidates": selection["candidates"]}
            if "selection_evidence" in selection:
                summary["selection_evidence"] = selection["selection_evidence"]
            return summary

    def explore(self, experiment, credential, frame):
        from doctor.issues.leakage.detect import LeakageDetector
        from doctor.issues.nulls.detect import NullDetector
        from doctor.base import DetectionContext

        with self._transaction() as db:
            record = self._load(db, experiment, credential)
            if record["state"] not in {"PARTITIONED", "EXPLORING"}:
                raise ResearchError("Development diagnosis is available before freezing.")
            frame = _verify_input(frame, record)
            config = _config(record)
            development = frame.iloc[record["outer_train"]].drop(columns=config.model_exclusions())
            ctx = DetectionContext(target_column=config.target, task_type=config.task, structural_leakage_only=True)
            issues = NullDetector().detect(development, ctx) + LeakageDetector().detect(development, ctx)
            record["state"] = "EXPLORING"
            self._save(db, experiment, record)
            self._event(db, experiment, "development_diagnosis", record["state"], rows=len(development))
            return {"state": record["state"], "mode": "exploratory", "rows": len(development),
                    "issues": [{"column": issue.column, "title": issue.title, "module": issue.module_id}
                               for issue in issues]}

    def invalidate(self, experiment, credential):
        with self._transaction() as db:
            record = self._load(db, experiment, credential)
            if record["state"] == "INVALIDATED":
                return {"state": record["state"]}
            record["state"] = "INVALIDATED"
            self._abort_pending(db, experiment, record)
            self._consume(db, experiment, record)
            self._save(db, experiment, record)
            self._event(db, experiment, "invalidate_or_declare_external_access", record["state"])
            return {"state": record["state"]}

    def evaluate(self, experiment, credential, frame):
        deadline = monotonic() + 1
        while True:
            with self._transaction() as db:
                record = self._load(db, experiment, credential)
                if record["state"] == "FINAL_EVALUATED":
                    self._event(db, experiment, "cached_final_result", record["state"])
                    return record["result"]
                if not record.get("pending_final_attempt"):
                    if record["state"] != "CONFIGURATION_FROZEN" or self._was_exposed(db, record):
                        raise ResearchError("Final scoring requires a frozen configuration and eligible holdout.")
                    frame = _verify_input(frame, record)
                    if record["runtime"] != runtime_versions():
                        raise ResearchError("Use the environment recorded during experiment creation.")
                    attempt = uuid.uuid4().hex
                    record["pending_final_attempt"] = attempt
                    self._consume(db, experiment, record)
                    self._save(db, experiment, record)
                    self._event(db, experiment, "final_scoring_started", record["state"], attempt_id=attempt)
                    break
            if monotonic() >= deadline:
                raise ResearchError("Final attempt already reserved. If its worker stopped, invalidate the experiment.")
            sleep(0.025)

        failure = None
        with self._transaction() as db:
            record = self._load(db, experiment, credential)
            if record.get("pending_final_attempt") != attempt:
                raise ResearchError("Final attempt was invalidated before scoring.")
            try:
                outcome, trace = _score_frozen(frame, record)
            except Exception as exc:
                failure = exc
                record["state"] = "INVALIDATED"
                self._event(db, experiment, "final_scoring_failed", record["state"],
                            attempt_id=attempt, error_type=type(exc).__name__)
            else:
                record.update(state="FINAL_EVALUATED", result=outcome, final_trace=trace)
                self._event(db, experiment, "final_scoring", record["state"],
                            attempt_id=attempt, rows=len(record["outer_test"]))
            del record["pending_final_attempt"]
            self._save(db, experiment, record)
        if failure is not None:
            message = str(failure) if isinstance(failure, ValueError) else "Final evaluation failed. The holdout was consumed."
            raise ResearchError(message) from failure
        return outcome

    def export(self, experiment, credential):
        with self._transaction() as db:
            record = self._load(db, experiment, credential)
            if record["state"] != "FINAL_EVALUATED":
                raise ResearchError("Export requires a completed final evaluation.")
            self._event(db, experiment, "export", record["state"])
            return {"format": FORMAT, "experiment": experiment, **record, "history": self._history(db, experiment)}


def _score_frozen(frame, record):
    config = _config(record)
    chosen = record["selection"]["chosen"]
    trace = []
    outcome = fit_and_score(frame.iloc[record["outer_train"]], frame.iloc[record["outer_test"]],
                            config, chosen["policy"], chosen["depth"], trace, phase="final")
    outcome["metric"] = "balanced_accuracy" if config.task == "classification" else "mae"
    if config.task == "regression":
        outcome["score"] *= -1
    return outcome, trace


def replay_research(frame, manifest):
    """Validate a completed artifact and reproduce its frozen deterministic outcome."""
    if (not isinstance(manifest, dict) or manifest.get("format") != FORMAT
            or manifest.get("state") != "FINAL_EVALUATED"):
        raise ResearchError("Expected a completed Research Mode manifest.")
    if manifest.get("runtime") != runtime_versions():
        raise ResearchError("Replay requires the recorded dependency versions.")
    try:
        frame = _verify_input(frame, manifest)
        config = _config(manifest)
        split = split_input(frame, config)
        if manifest["outer_train"] != split.train_indices or manifest["outer_test"] != split.test_indices:
            raise ResearchError("Manifest partitions differ from the declared split.")
        selection = select_policy(frame.iloc[split.train_indices], config)
        if selection != manifest["selection"]:
            raise ResearchError("Replayed development selection differs from recorded evidence.")
        outcome, trace = _score_frozen(frame, manifest)
        if (outcome != manifest["result"] or trace != manifest["final_trace"]
                or sum(event.get("action") == "final_scoring" for event in manifest["history"]) != 1):
            raise ResearchError("Replayed final evidence or lifecycle differs from the manifest.")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ResearchError("Malformed research manifest.") from exc
    return outcome
