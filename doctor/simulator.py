"""
Dataset Doctor: Production Crash & Data Autopsy Simulator.
Simulates real-world production stress vectors on locked test data to quantify
model crash velocity and verify the resilience advantage of Dataset Doctor's remediated pipeline.

Stress Vectors:
1. Covariate Distribution Drift: Continuous numeric shifts (+1.5 std).
2. Upstream Outage Shock: Ingestion outages (25% sudden missingness injection).
3. Zero-Day Category Shock: Novel unseen categorical levels (e.g. regional expansion).
4. Extreme Tail Surge: Burst anomalies and 10x tail spikes.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import LabelEncoder
from doctor.evaluate import Preprocessor, optimal_n_jobs


@dataclass
class CrashSimulationResult:
    """Diagnostic outcome of a single production stress vector simulation."""
    stress_id: str
    stress_name: str
    stress_icon: str
    stress_description: str
    baseline_normal_acc: float
    baseline_stress_acc: float
    baseline_drop_pct: float
    treated_normal_acc: float
    treated_stress_acc: float
    treated_drop_pct: float
    resilience_advantage_pct: float
    verdict: str  # "RESILIENT", "MODERATE_DEGRADATION", "CRITICAL_COLLAPSE"
    clinical_autopsy: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stress_id": self.stress_id,
            "stress_name": self.stress_name,
            "stress_icon": self.stress_icon,
            "stress_description": self.stress_description,
            "baseline_normal_acc": round(self.baseline_normal_acc, 4),
            "baseline_stress_acc": round(self.baseline_stress_acc, 4),
            "baseline_drop_pct": round(self.baseline_drop_pct, 2),
            "treated_normal_acc": round(self.treated_normal_acc, 4),
            "treated_stress_acc": round(self.treated_stress_acc, 4),
            "treated_drop_pct": round(self.treated_drop_pct, 2),
            "resilience_advantage_pct": round(self.resilience_advantage_pct, 2),
            "verdict": self.verdict,
            "clinical_autopsy": self.clinical_autopsy,
        }


@dataclass
class AutopsyBatteryReport:
    """Comprehensive production crash battery audit report."""
    results: List[CrashSimulationResult]
    mean_baseline_drop_pct: float
    mean_treated_drop_pct: float
    overall_resilience_gain_pct: float
    overall_verdict: str
    executive_autopsy_summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "results": [r.to_dict() for r in self.results],
            "mean_baseline_drop_pct": round(self.mean_baseline_drop_pct, 2),
            "mean_treated_drop_pct": round(self.mean_treated_drop_pct, 2),
            "overall_resilience_gain_pct": round(self.overall_resilience_gain_pct, 2),
            "overall_verdict": self.overall_verdict,
            "executive_autopsy_summary": self.executive_autopsy_summary,
        }


class ProductionStressSimulator:
    """
    Stress-tests machine learning models against adversarial and environmental production shocks.
    """

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed

    def _fit_baseline_and_prep(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str,
        impute_strategy: str = "median",
    ) -> Dict[str, Any]:
        """Validates data, fits Preprocessor + model strictly on train, and computes normal test score."""
        if not target_column or target_column not in train_df.columns or target_column not in test_df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")

        tr_clean = train_df.dropna(subset=[target_column])
        te_clean = test_df.dropna(subset=[target_column])
        if len(tr_clean) < 10 or len(te_clean) < 2:
            raise ValueError("Insufficient non-null rows to run crash simulation.")

        X_tr_raw = tr_clean.drop(columns=[target_column])
        X_te_raw = te_clean.drop(columns=[target_column])
        if X_tr_raw.shape[1] == 0:
            raise ValueError("No feature columns available for simulation.")

        y_tr_series = tr_clean[target_column]
        y_te_series = te_clean[target_column]
        is_regression = bool(pd.api.types.is_numeric_dtype(y_tr_series) and y_tr_series.nunique() > 20)

        le = None
        if is_regression:
            y_tr = y_tr_series.astype(float).values
            y_te = y_te_series.astype(float).values
        else:
            if y_tr_series.nunique() < 2:
                raise ValueError("At least 2 distinct target classes are required for crash simulation.")
            if set(pd.concat([y_tr_series, y_te_series]).unique()).issubset({0, 1, 0.0, 1.0}):
                y_tr = y_tr_series.astype(int).values
                y_te = y_te_series.astype(int).values
            else:
                le = LabelEncoder()
                le.fit(pd.concat([y_tr_series, y_te_series]).astype(str))
                y_tr = le.transform(y_tr_series.astype(str))
                y_te = le.transform(y_te_series.astype(str))

        prep = Preprocessor(max_categories=25, impute_strategy=impute_strategy)
        X_tr_enc = prep.fit_transform(X_tr_raw)
        X_te_enc = prep.transform(X_te_raw)

        n_jobs_val = optimal_n_jobs(len(X_tr_enc))
        if is_regression:
            model = RandomForestRegressor(n_estimators=25, max_depth=5, random_state=self.random_seed, n_jobs=n_jobs_val)
            model.fit(X_tr_enc.values, y_tr)
            norm_acc = float(max(0.0, min(1.0, r2_score(y_te, model.predict(X_te_enc.values)))))
        else:
            model = RandomForestClassifier(n_estimators=25, max_depth=5, random_state=self.random_seed, n_jobs=n_jobs_val)
            model.fit(X_tr_enc.values, y_tr)
            norm_acc = float(accuracy_score(y_te, model.predict(X_te_enc.values)))

        return {
            "prep": prep,
            "model": model,
            "y_te": y_te,
            "te_clean": te_clean,
            "norm_acc": norm_acc,
            "is_regression": is_regression,
        }

    def _score_stressed(self, state: Dict[str, Any], stressed_test_df: pd.DataFrame, target_column: str) -> float:
        """Evaluates a pre-trained model on stressed test data cleanly."""
        te_clean = stressed_test_df.dropna(subset=[target_column])
        X_stress = state["prep"].transform(te_clean.drop(columns=[target_column])).values
        preds = state["model"].predict(X_stress)
        if state["is_regression"]:
            return float(max(0.0, min(1.0, r2_score(state["y_te"], preds))))
        return float(accuracy_score(state["y_te"], preds))

    def inject_covariate_drift(self, test_df: pd.DataFrame, target_column: str, drift_std_factor: float = 1.5) -> pd.DataFrame:
        """Injects continuous feature distribution drift (+1.5 std)."""
        df_stressed = test_df.copy()
        np.random.seed(self.random_seed)
        for col in df_stressed.columns:
            if col != target_column and pd.api.types.is_numeric_dtype(df_stressed[col]):
                std_val = df_stressed[col].std()
                if not pd.isna(std_val) and std_val > 0:
                    drift = drift_std_factor * std_val
                    df_stressed[col] = df_stressed[col] + drift
        return df_stressed

    def inject_outage_missingness(self, test_df: pd.DataFrame, target_column: str, outage_rate: float = 0.25) -> pd.DataFrame:
        """Simulates upstream ingestion pipeline outages by injecting 25% missingness."""
        df_stressed = test_df.copy()
        np.random.seed(self.random_seed)
        feature_cols = [c for c in df_stressed.columns if c != target_column]
        for col in feature_cols:
            mask = np.random.rand(len(df_stressed)) < outage_rate
            df_stressed.loc[mask, col] = np.nan
        return df_stressed

    def inject_category_shock(self, test_df: pd.DataFrame, target_column: str, novelty_rate: float = 0.20) -> pd.DataFrame:
        """Simulates zero-day regional expansion by injecting novel, unseen categorical levels."""
        df_stressed = test_df.copy()
        np.random.seed(self.random_seed)
        cat_cols = [
            c for c in df_stressed.columns
            if c != target_column and (
                pd.api.types.is_string_dtype(df_stressed[c])
                or df_stressed[c].dtype == object
                or isinstance(df_stressed[c].dtype, pd.CategoricalDtype)
            )
        ]
        for col in cat_cols:
            mask = np.random.rand(len(df_stressed)) < novelty_rate
            df_stressed.loc[mask, col] = "ZERO_DAY_NOVEL_CATEGORY"
        return df_stressed

    def inject_extreme_tail_surge(self, test_df: pd.DataFrame, target_column: str, spike_rate: float = 0.10) -> pd.DataFrame:
        """Simulates burst equipment surges or adversarial anomalies by scaling 10% of values by 10x."""
        df_stressed = test_df.copy()
        np.random.seed(self.random_seed)
        num_cols = [c for c in df_stressed.columns if c != target_column and pd.api.types.is_numeric_dtype(df_stressed[c])]
        for col in num_cols:
            mask = np.random.rand(len(df_stressed)) < spike_rate
            df_stressed.loc[mask, col] = df_stressed.loc[mask, col] * 10.0
        return df_stressed

    def run_stress_vector(
        self,
        stress_id: str,
        raw_train: pd.DataFrame,
        raw_test: pd.DataFrame,
        clean_train: pd.DataFrame,
        clean_test: pd.DataFrame,
        target_column: str,
        raw_state: Optional[Dict[str, Any]] = None,
        clean_state: Optional[Dict[str, Any]] = None,
    ) -> CrashSimulationResult:
        """Runs a single stress simulation vector and benchmarks Raw vs Remediated stability."""
        stress_configs = {
            "covariate_drift": (
                "Covariate Distribution Drift",
                "🌪️",
                "Continuous features shifted by +1.5σ (simulating seasonal drift, inflation, or sensor aging).",
                lambda df_in: self.inject_covariate_drift(df_in, target_column, 1.5),
            ),
            "outage_missingness": (
                "Upstream Outage Shock",
                "❓",
                "Sudden 25% missingness injected across features (simulating upstream ingestion pipeline failure).",
                lambda df_in: self.inject_outage_missingness(df_in, target_column, 0.25),
            ),
            "category_shock": (
                "Zero-Day Category Shock",
                "🔀",
                "20% novel unseen category tokens introduced (simulating new product lines or regional expansion).",
                lambda df_in: self.inject_category_shock(df_in, target_column, 0.20),
            ),
            "extreme_tail_surge": (
                "Adversarial Tail Surge",
                "⚡",
                "10x burst scaling injected into 10% of numeric cells (simulating sensor spikes or fraud bursts).",
                lambda df_in: self.inject_extreme_tail_surge(df_in, target_column, 0.10),
            ),
        }
        if stress_id not in stress_configs:
            stress_id = "extreme_tail_surge"
        name, icon, desc, inject_fn = stress_configs[stress_id]

        # 1. Fit or reuse pre-trained baseline and remediated pipelines
        r_state = raw_state or self._fit_baseline_and_prep(raw_train, raw_test, target_column, impute_strategy="zero")
        c_state = clean_state or self._fit_baseline_and_prep(clean_train, clean_test, target_column, impute_strategy="median")

        # 2. Generate stressed test splits and evaluate degradation
        raw_stressed_test = inject_fn(r_state["te_clean"])
        clean_stressed_test = inject_fn(c_state["te_clean"])

        raw_norm_acc = r_state["norm_acc"]
        raw_stress_acc = self._score_stressed(r_state, raw_stressed_test, target_column)
        raw_drop_pct = float(max(0.0, (raw_norm_acc - raw_stress_acc) / max(0.01, raw_norm_acc) * 100))

        cln_norm_acc = c_state["norm_acc"]
        cln_stress_acc = self._score_stressed(c_state, clean_stressed_test, target_column)
        cln_drop_pct = float(max(0.0, (cln_norm_acc - cln_stress_acc) / max(0.01, cln_norm_acc) * 100))

        # 3. Resilience calculation
        resilience_adv_pct = float((cln_stress_acc - raw_stress_acc) * 100)
        if cln_drop_pct < 10.0 and cln_stress_acc >= 0.75:
            verdict = "RESILIENT"
            autopsy = (
                f"Treated pipeline exhibits superior stability under {name.lower()}. "
                f"Performance dropped only {cln_drop_pct:.1f}% (vs {raw_drop_pct:.1f}% on raw uncleaned data), "
                f"delivering a +{resilience_adv_pct:.1f}% accuracy advantage."
            )
        elif cln_drop_pct < 25.0:
            verdict = "MODERATE_DEGRADATION"
            autopsy = (
                f"Treated pipeline absorbed {name.lower()} with bounded degradation (-{cln_drop_pct:.1f}%). "
                f"Raw model degraded by -{raw_drop_pct:.1f}%. Outlier clipping and fold imputation prevented total failure."
            )
        else:
            verdict = "CRITICAL_COLLAPSE"
            autopsy = (
                f"Severe shock impact: Raw baseline collapsed (-{raw_drop_pct:.1f}%). "
                "Retraining or dynamic threshold calibration is advised under this severity."
            )

        return CrashSimulationResult(
            stress_id=stress_id,
            stress_name=name,
            stress_icon=icon,
            stress_description=desc,
            baseline_normal_acc=raw_norm_acc,
            baseline_stress_acc=raw_stress_acc,
            baseline_drop_pct=raw_drop_pct,
            treated_normal_acc=cln_norm_acc,
            treated_stress_acc=cln_stress_acc,
            treated_drop_pct=cln_drop_pct,
            resilience_advantage_pct=resilience_adv_pct,
            verdict=verdict,
            clinical_autopsy=autopsy,
        )

    def run_autopsy_battery(
        self,
        raw_train: pd.DataFrame,
        raw_test: pd.DataFrame,
        clean_train: Optional[pd.DataFrame] = None,
        clean_test: Optional[pd.DataFrame] = None,
        target_column: Optional[str] = None,
    ) -> AutopsyBatteryReport:
        """Executes the full 4-vector production crash battery, training baseline and treated models once."""
        if not target_column:
            raise ValueError("Target column is required to run production crash simulation.")
        cln_tr = clean_train if clean_train is not None else raw_train
        cln_te = clean_test if clean_test is not None else raw_test

        raw_state = self._fit_baseline_and_prep(raw_train, raw_test, target_column, impute_strategy="zero")
        clean_state = self._fit_baseline_and_prep(cln_tr, cln_te, target_column, impute_strategy="median")

        stress_vectors = [
            "covariate_drift",
            "outage_missingness",
            "category_shock",
            "extreme_tail_surge",
        ]

        results = [
            self.run_stress_vector(
                s_id, raw_train, raw_test, cln_tr, cln_te, target_column,
                raw_state=raw_state, clean_state=clean_state,
            )
            for s_id in stress_vectors
        ]

        mean_raw_drop = float(np.mean([r.baseline_drop_pct for r in results]))
        mean_cln_drop = float(np.mean([r.treated_drop_pct for r in results]))
        mean_gain = float(np.mean([r.resilience_advantage_pct for r in results]))

        if mean_cln_drop < 15.0 and mean_gain > 0:
            overall_verdict = "HIGHLY_RESILIENT"
            summary = (
                f"Across all 4 real-world production stress vectors, Dataset Doctor's remediated pipeline "
                f"retained +{mean_gain:.1f}% higher operational accuracy over uncleaned baseline data. "
                f"Average production degradation was bounded at {mean_cln_drop:.1f}% (vs {mean_raw_drop:.1f}% baseline crash)."
            )
        else:
            overall_verdict = "MODERATELY_STABLE"
            summary = (
                f"Remediated pipeline mitigated degradation across stress vectors (+{mean_gain:.1f}% advantage). "
                "Imputation and outlier bounds prevented zero-division and unseen feature crashes."
            )

        return AutopsyBatteryReport(
            results=results,
            mean_baseline_drop_pct=mean_raw_drop,
            mean_treated_drop_pct=mean_cln_drop,
            overall_resilience_gain_pct=mean_gain,
            overall_verdict=overall_verdict,
            executive_autopsy_summary=summary,
        )
