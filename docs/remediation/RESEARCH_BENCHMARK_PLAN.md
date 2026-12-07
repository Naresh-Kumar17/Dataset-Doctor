# Research benchmark plan

## Estimand and comparators

Measure the effect of adopting a **treatment selection policy** on locked deployment-like data. Pre-register equal estimator families, model search budget, training seeds and outer splits for six arms. Use native estimator missing-data handling, conventional scikit-learn, a stated rule-based selector, Dataset Doctor offline, Dataset Doctor with remote advice, and Dataset Doctor supervised by a human. Human and provider variants use the same training-only artifacts and fixed budgets.

## Design

- Recruit public datasets spanning target structure, realistic sizes, entity dependence, timestamps, and varied defect rates. Include untouched controls, validated injected defects, legitimate rare values, nonlinear features and paired availability/provenance scenarios.
- Freeze outer partitions before any analyst or provider sees labels or feature summaries. Use group-separated or chronological inner validation where needed. In every inner split rerun diagnosis, policy selection, fitting and preprocessing. Apply the resulting policy once on the outer fold.
- Randomize arms or order for human evaluators, blind them to outcomes, record time and decisions, and avoid cross-arm feedback. Fix provider model versions and prompt policy. Separate preauthorized provider runs from offline runs and audit feature disclosures.
- Predefine a primary metric per task. Track macro F1, PR-AUC, calibration, balanced accuracy, MAE/RMSE, detector precision/recall, harmful-treatment rate, abstentions, replay agreement, runtime and memory. Compare decision quality with an oracle selected from a separate research-development set.
- Analyze paired contrasts at the dataset or independent cohort level, with hierarchical or cluster bootstrap intervals where the sample supports them. Treat repeated inner folds and repeated outer splits as dependent. Disclose exploratory multiplicity and report per-dataset failures.
- Ablate diagnostic signals, structured partitioning, remediation search, model selection, provider advice and human overrides. Pre-register handling of unsupported datasets and failed runs. Archive the splits, code, configurations and replay fingerprints.

Start data collection after the release boundary gates in [release readiness](RELEASE_READINESS.md). Current results support no superiority claim.
