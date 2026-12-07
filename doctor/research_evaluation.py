"""Bounded, deterministic selection on development rows and single outer scoring."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from doctor.base import Decision, DetectionContext
from doctor.evaluate import advisor_validation_folds
from doctor.issues.nulls.advise import NullAdvisor
from doctor.issues.nulls.detect import NullDetector
from doctor.pipeline import fit_evaluation_remediation
from doctor.split import SplitConfig, split_dataset

POLICIES = ("native", "conventional", "rule", "doctor")
DEPTHS = (4, 8)
MODEL_TREES = 24
MAX_ROWS = 15_000
MAX_COLUMNS = 100
MAX_CATEGORIES = 64
MAX_DENSE_CELLS = 8_000_000


def _fitted_fingerprint(preprocess, forest, x_fit):
    digest = sha256()
    transformed = np.asarray(preprocess.transform(x_fit), dtype="<f8")
    digest.update(transformed.tobytes())
    for tree in forest.estimators_:
        for field in ("children_left", "children_right", "feature", "threshold", "value"):
            digest.update(np.asarray(getattr(tree.tree_, field)).astype("<f8").tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ResearchConfig:
    target: str
    task: Literal["classification", "regression"]
    seed: int = 42
    group: str | None = None
    time: str | None = None
    policies: tuple[str, ...] = POLICIES
    excluded_features: tuple[str, ...] = ()

    def split_config(self):
        return SplitConfig(random_state=self.seed, group_column=self.group, time_column=self.time)

    def to_dict(self):
        return {**asdict(self), "policies": list(self.policies), "excluded_features": list(self.excluded_features)}

    def model_exclusions(self):
        return list(dict.fromkeys([*self.excluded_features, *([self.group or self.time] if self.group or self.time else [])]))


def prepare_input(frame, config):
    if not isinstance(config.target, str) or config.target not in frame:
        raise ValueError("Specify a target column present in the dataset.")
    if config.task not in {"classification", "regression"}:
        raise ValueError("Research mode requires explicit classification or regression.")
    if type(config.seed) is not int or not 0 <= config.seed < 2**32:
        raise ValueError("Seed must be an integer between 0 and 4294967295.")
    if config.group and config.time:
        raise ValueError("Choose one group or timestamp column.")
    if not config.policies or len(set(config.policies)) != len(config.policies) or not set(config.policies) <= set(POLICIES):
        raise ValueError("Choose one or more distinct supported research policies.")
    if not 30 <= len(frame) <= MAX_ROWS or not 2 <= frame.shape[1] <= MAX_COLUMNS:
        raise ValueError(f"Research mode supports 30–{MAX_ROWS} rows and 2–{MAX_COLUMNS} columns.")
    if not frame.columns.is_unique or any(not isinstance(column, str) for column in frame.columns):
        raise ValueError("Research mode requires unique string column names.")
    if frame[config.target].isna().any() or frame[config.target].isin(["", "?", "NaN", "nan", "null"]).any():
        raise ValueError("Resolve missing or ambiguous target labels before creating the experiment.")
    if config.task == "regression" and not pd.api.types.is_numeric_dtype(frame[config.target]):
        raise ValueError("Regression requires a numeric target.")
    partition_key = config.group or config.time
    if partition_key and (partition_key not in frame or partition_key == config.target):
        raise ValueError("The split column must be a present non-target column.")
    if config.target in config.excluded_features or not set(config.excluded_features) <= set(frame.columns):
        raise ValueError("Excluded features must be existing non-target columns.")
    features = frame.drop(columns=[config.target])
    if features.drop(columns=config.model_exclusions()).shape[1] == 0:
        raise ValueError("Research mode requires a feature other than the partition key.")
    return frame.reset_index(drop=True)


def split_input(frame, config):
    split = split_dataset(frame, config.target, config.task, config=config.split_config())
    if split.dropped_target_rows:
        raise ValueError("Resolve missing target labels before creating the experiment.")
    excluded = [config.target, *config.model_exclusions()]
    duplicate_keys = pd.util.hash_pandas_object(frame.drop(columns=excluded), index=False)
    if set(duplicate_keys.loc[split.train_indices]) & set(duplicate_keys.loc[split.test_indices]):
        raise ValueError("Identical feature records cross the outer split. Deduplicate or group those records.")
    return split


def development_folds(development, config):
    ctx = DetectionContext(task_type=config.task, random_seed=config.seed,
                           group_column=config.group, time_column=config.time)
    folds = advisor_validation_folds(development, config.target, ctx,
                                     classification=config.task == "classification")
    if config.task == "classification":
        classes = set(development[config.target])
        if len(classes) < 2 or any(set(development.iloc[fit][config.target]) != classes
                                   or set(development.iloc[validate][config.target]) != classes
                                   for fit, validate in folds):
            raise ValueError("Every development fold needs all classes. Add independent labeled rows, groups or periods.")
    elif any(len(validate) < 2 for _, validate in folds):
        raise ValueError("Each regression validation fold requires at least two rows.")
    excluded = [config.target, *config.model_exclusions()]
    feature_hashes = pd.util.hash_pandas_object(development.drop(columns=excluded), index=False)
    if any(set(feature_hashes.iloc[fit]) & set(feature_hashes.iloc[validate]) for fit, validate in folds):
        raise ValueError("Identical feature records cross a development fold. Deduplicate or group those records.")
    return folds


def _doctor_decisions(fit, config):
    ctx = DetectionContext(target_column=config.target, task_type=config.task, random_seed=config.seed)
    decisions = []
    for issue in NullDetector().detect(fit, ctx):
        if issue.column is None or issue.column == config.target:
            continue
        option = NullAdvisor().advise(issue, fit, config.target, ctx, measure=False).recommended
        if option in {"mean", "median", "mode", "add_indicator"}:
            decisions.append(Decision("nulls", issue.column, option, {}, "research_rule"))
    return decisions


def _model_frames(fit, validate, target):
    fit, validate = fit.copy(), validate.copy()
    for name in fit.columns.drop(target):
        training = fit[name].replace("", np.nan)
        held_out = validate[name].replace("", np.nan)
        numeric = pd.to_numeric(training, errors="coerce")
        observed = training.notna()
        is_numeric = pd.api.types.is_numeric_dtype(training) or (
            observed.any() and numeric[observed].notna().all()
            and not training[observed].astype(str).str.match(r"0\d+\Z").any()
        )
        if is_numeric:
            fit[name] = numeric.astype(float).replace([np.inf, -np.inf], np.nan)
            validate[name] = pd.to_numeric(held_out, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            fit[name] = training.astype(object).where(observed, np.nan)
            validate[name] = held_out.astype(object).where(held_out.notna(), np.nan)
    return fit, validate


def fit_and_score(fit, validate, config, policy, depth, trace, *, phase):
    """Fit a fresh model and transformations from the provided fitting rows."""
    drop = config.model_exclusions()
    fit, validate = _model_frames(fit.drop(columns=drop), validate.drop(columns=drop), config.target)
    trace.append({"component": "feature_type_inference", "phase": phase, "rows": fit.index.tolist()})
    decisions = []
    if policy == "rule":
        for column in fit.drop(columns=config.target).select_dtypes(include="number"):
            if fit[column].isna().any():
                decisions.append(Decision("nulls", column, "median", {}, "research_rule"))
    elif policy == "doctor":
        trace.append({"component": "null_diagnosis_and_advice", "phase": phase, "rows": fit.index.tolist()})
        decisions = _doctor_decisions(fit, config)
    if decisions:
        trace.append({"component": "remediation", "phase": phase, "rows": fit.index.tolist()})
        fit, validate = fit_evaluation_remediation(fit, validate, config.target, decisions)

    x_fit = fit.drop(columns=config.target)
    x_val = validate.drop(columns=config.target)
    numbers = x_fit.select_dtypes(include="number").columns.tolist()
    categories = x_fit.columns.difference(numbers, sort=False).tolist()
    cardinalities = x_fit[categories].nunique(dropna=False)
    if len(categories) and cardinalities.max() > MAX_CATEGORIES:
        raise ValueError(f"Research mode supports at most {MAX_CATEGORIES} observed levels per categorical feature.")
    encoded_width = len(numbers) + int(cardinalities.sum())
    if max(len(x_fit), len(x_val)) * encoded_width > MAX_DENSE_CELLS:
        raise ValueError("The encoded matrix exceeds Research Mode's size limit. Remove high-cardinality features.")
    numeric = SimpleImputer(strategy="median", keep_empty_features=True) if policy == "conventional" else "passthrough"
    preprocess = ColumnTransformer([
        ("numeric", numeric, numbers),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])
    classifier = config.task == "classification"
    model_type = RandomForestClassifier if classifier else RandomForestRegressor
    model = make_pipeline(preprocess, model_type(n_estimators=MODEL_TREES, max_depth=depth,
                                                 random_state=config.seed, n_jobs=1))
    trace.append({"component": "preprocessor_and_estimator", "phase": phase, "rows": x_fit.index.tolist()})
    model.fit(x_fit, fit[config.target])
    if classifier and not set(validate[config.target]).issubset(set(fit[config.target])):
        raise ValueError("Evaluation contains a class absent from its fitting partition.")
    predictions = model.predict(x_val)
    score = (balanced_accuracy_score(validate[config.target], predictions) if classifier
             else -mean_absolute_error(validate[config.target], predictions))
    return {"score": float(score), "predictions": predictions.tolist(),
            "fitted_sha256": _fitted_fingerprint(preprocess, model[-1], x_fit) if phase == "final" else None,
            "features": preprocess.get_feature_names_out().tolist(),
            "decisions": [{"column": decision.column, "option": decision.option_id} for decision in decisions]}


def select_policy(development, config):
    trace = []
    folds = development_folds(development, config)
    candidates = []
    for policy in config.policies:
        for depth in DEPTHS:
            scores = [fit_and_score(development.iloc[fit], development.iloc[val], config, policy, depth,
                                    trace, phase=f"inner_{index}")["score"]
                      for index, (fit, val) in enumerate(folds)]
            candidates.append({"policy": policy, "depth": depth, "mean": float(np.mean(scores))})
    chosen = max(candidates, key=lambda candidate: candidate["mean"])
    return {"chosen": chosen, "candidates": candidates, "trace": trace,
            "folds": [{"fit": development.iloc[fit].index.tolist(), "validation": development.iloc[val].index.tolist()}
                      for fit, val in folds]}
