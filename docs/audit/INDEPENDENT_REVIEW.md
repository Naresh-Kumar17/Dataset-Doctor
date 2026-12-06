# Independent Dataset Doctor review

Review date 2026-12-06. Scope includes the committed modeling and diagnostics changes after `42da12e` through `50d6e60`, the subsequent workspace diff, CI, audit tools, and all six reports in this directory. The workspace changes were the review baseline. Measurements below refer to local Windows x64 execution unless stated otherwise.

## 1. Confirmed remaining defects

| Area | Finding and consequence |
|---|---|
| Random web model views | The Split & Evaluate baseline now starts from the original upload. Multi-Model Evaluation, Error Analysis, Explainability and the stress workflows can still operate on a working dataset cleaned before partitioning. They can inherit whole-dataset decisions, row selection, or incorrect raw alignment after index-changing transformations. The multi-model page labels results from edited datasets exploratory. |
| Small and heterogeneous holdouts | Some grouped and chronological cohorts lack classes or enough timestamps to score. Thin random CV folds can also lack rare classes. Baseline and experiment code use different PR summary conventions, and multiclass weighted recall equals accuracy. Several unavailable metrics are represented by zero or omitted without a consistent reason. Multi-model regression can exclude target values that fail numeric coercion. |
| Replay and provenance | The standalone CLI replays cleaning on one CSV. It does not reconstruct train/test files or verify the manifest. The legacy test-output argument is unused. Live fixers and generated code implement separate transformation logic. Some replay cases, including canonical versus recorded order and imbalanced resampling, still lack end-to-end equivalence guarantees. |
| Policy versus execution | The split-mode controls are implemented. The web leakage action rejects advisory split requests, while the fixer and generated script can represent them as metadata-only decisions. Policy acknowledgements can affect training-readiness scores without establishing that production mitigations were implemented. Structured SDK/MCP fitting can still use the split key indirectly as an imputation predictor even though the evaluator removes the key before modeling. |
| Deployment and export boundaries | MCP reads and writes files with host-process privileges. Anonymous web sessions are process-local, and the store lock protects the session lookup and registry rather than the whole read–modify–write cycle. Cleaning exports that embed KNN donors can contain training-derived values. |

## 2. Additional fixes implemented

- Split random web baseline evaluation from the original upload and replay feature remediation inside each training fold. Replaying KNN and iterative imputation now forces exclusion of the real target. Multivariate outlier replay recalculates learned row selections. Training-only label resampling works again and leaves the holdout intact. Held-out interpolation uses the training fallback, including in generated code. [Web baseline](../../app/routes/issues.py) · [Evaluator](../../doctor/evaluate.py) · [Imputer](../../doctor/issues/nulls/fix.py)
- Correct the multiclass majority baseline’s precision, recall, and F1 using actual predictions. Reject classification holdouts with unseen classes and training partitions with only one class. Preserve case-insensitive baseline task names. Keep the configured target-encoding seed using the integer CV API on older supported scikit-learn releases and the splitter API on 1.9+. [scikit-learn 1.4 API](https://scikit-learn.org/1.4/modules/generated/sklearn.preprocessing.TargetEncoder.html) · [scikit-learn 1.9 API](https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.TargetEncoder.html)
- Keep categorical and nonlinear proxy findings available for review without using association strength as proof of leakage. Correct the target-clone and clean CLI language so it describes observations.
- Respect short stream reads within the byte budget. Guard CSV headers and text cells against formula interpretation while preserving blank fields and numeric negatives. Use the ASGI peer for rate limiting and leave trusted forwarding to server configuration.
- Publish MCP remediation state only after fitting, transforming, and checking holdout identity and labels. Record pipeline decisions after successful fitting. Fix the standalone export’s duplicate entry point and test that execution reads the configured input and writes the requested output. [MCP](../../doctor/mcp.py) · [Pipeline](../../doctor/pipeline.py) · [Exporter](../../doctor/export.py)
- Make the CLI audit work with CP1252 redirected output. Require a fresh executable check to credit a passing benchmark gate, serialize NumPy scalars in its summary, and make the representative benchmark fail if an oversize stream is accepted or the planted NaN columns are misidentified.

## 3. Independently verified test results

### Execution

The reused verification environment reported CPython 3.14.7. All 49 installed distributions checked against the Windows constraints matched, and `pip check` passed. The initial sandboxed test run encountered Windows file access errors during fixture setup and session teardown. Those results did not provide a clean baseline. A subsequent normal-permissions run passed 275 cases before the final changes.

The final coverage run passed **279 tests**, with zero failures, skips or xfails and one Starlette TestClient deprecation warning. Statement coverage across `app` and `doctor` was **71%**. The final coverage run reported 923.31 s. An earlier coverage run reported 167.94 s and caught an intermediate regression where proxy findings lost subtype-specific explanations. The regression was fixed before the final suite. These runtimes do not establish a controlled performance trend.

The final serial benchmark run exited zero with **19 passing gates and zero skips**. The multi-model gate measured 1.171 s against the unchanged 4.0 s budget. The first gate attempt stopped in the CLI on CP1252 output. The corrected CLI also passed a subprocess regression using that encoding.

Run the suite with `python -m pytest -q -ra --tb=line -p no:cacheprovider`. To collect coverage, run `python -m coverage run --source=app,doctor -m pytest -q -ra --tb=line -p no:cacheprovider`, then `python -m coverage report`. Run the gate suite with `python -m doctor.bench --all` in a scratch copy to preserve the existing summary. The independent run redirected only the benchmark summary path. Static checks reported 100 files needing formatting, 68 mypy errors across 19 files from the loader entry point, and existing repository-wide Ruff debt. Ruff’s undefined-name check passed after the benchmark serializer fix.

### Representative benchmarks

`python -m tools.audit_benchmark` reproduced the prior point estimates at the reported precision. The clean and corrupted training runs used identical test rows.

| Fixture | Metric | Original training | Injected missingness |
|---|---|---:|---:|
| Iris | Accuracy | 0.9000 | 0.9333 |
| Wine | Accuracy | 1.0000 | 0.9722 |
| Diabetes | RMSE | 55.1743 | 55.7322 |
| Diabetes | MAE | 44.7654 | 45.0791 |

The NaN column check found 3 true positives, 27 true negatives, zero false positives, and zero false negatives across three training sets. The oversized stream was rejected after 100,001 bytes, with 101,207 bytes of peak traced Python allocations in this run. A direct same-process comparison against the loader from `50d6e60` reproduced the original 7,999,999-byte read and 8,001,014-byte peak. The current loader consumed 100,001 bytes with a 100,767-byte peak in that comparison. The 1-million-row, two-column CSV parsed in 0.359 s. The 100-row, 1,000-column CSV parsed in 0.034 s. Four concurrent in-process upload/profile requests completed in 0.271–0.278 s and each returned only its own marker. These are single-run wall times. The Playwright smoke test passed in headless Chrome on a loopback server and covered upload, target locking, and diagnostic risk rendering.

### Test and gate validity

- The earlier fold-fit observer delegates to the real imputer, but its median-only fixture could pass while multivariate transforms used outcomes or while resampling failed. The added regression inspects actual fitted features and actual transformed training and held-out frames. The older export test imported the script and verified a function without invoking its entry point. The new case executes the entry point and checks the output contents and side effects.
- The existing security test modeled a trusted proxy without checking the application’s trust boundary. Its replacement uses a Starlette request and checks that untrusted forwarding headers do not determine the address. CSV assertions now parse the response and check fields and headers.
- No explicit pytest skip or xfail markers were found in the inspected suite. The earlier power-transform advisor assertion could pass without checking any options when the detector found no issue. It now uses a known skewed case and requires both options in the expected order. Presence of an F1 field or a page heading establishes workflow execution and does not establish the validity of the F1 calculation or partition. Several gate counters total checks passed rather than anomalies found. The planted null gate separately checks its fixture’s known counts.
- Fixed planted counts, exact formula expectations and deterministic partitions serve as regression oracles. Passing seeded fixtures supplies no evidence against benchmark overfitting. The one positive feature per public dataset covers native NaNs only and has no power to validate sentinel, proxy, anomaly, group, or fuzzy-duplicate detection.

### Prior report claims checked

| Claims | Independent disposition |
|---|---|
| Repository A1–A4 | The stream budget and two-column TSV/semicolon behavior have direct tests. The original unbounded read and peak allocation reproduced against the committed loader. Offline risk is qualitative. The exporter imports data libraries and optional method-specific dependencies. SHA-256 compares a CSV representation. |
| A5 and A13 | Group and time options now have real split and evaluation paths. The web decision endpoint still rejects the advisory action with 422. Structured web baseline and model diagnostics use original data. SDK and MCP baseline can replay decisions within training folds. Scope differs across entry points. |
| A6–A7 | MAE and RMSE deltas use the correct direction and the comparison verdict uses the primary delta. The threshold is a one-baseline-fold-standard-deviation rule with a 0.0001 floor. It supplies no inferential result. |
| A8–A9 | Public consultation entry points default to offline and missing quality evidence is described as unassessed. Explicit provider calls remain capable of sharing diagnostic metadata. |
| A10–A12 | Pearson correlation generates a possible finding. The same provenance rule now covers nonlinear and categorical proxies. Simulator prose reports signed score differences for four synthetic stresses. Exported paths are quoted and tested by executing the script. |
| A14 | The exact pinned list returned no known vulnerabilities in the independent advisory scan. The historical 44-advisory count for old pins and the separate unpinned dependency resolution were not reproduced. |
| A15–A17 | Model-family selection uses training-only validation, with an existing test that changes final labels and checks that rankings stay fixed. Multi-model classification rejects unseen holdout classes rather than filtering them, and the baseline now does the same. Both reject unsupported task names. |
| Scientific, test and release reports | Offline risk penalties and simulator thresholds are source-defined heuristics. Earlier point-in-time test counts and timings are historical. The repository still references an absent license. The hosted workflow and cross-platform floor environments were not run. |

## 4. Scientific correctness assessment

Train-fitted preprocessors, structured partitioning and training-only model-family selection are sound starting points. Their validity still depends on entity definitions, prediction time, feature lineage, and when remediation decisions were chosen. Adaptive choices based on repeatedly displayed test results require a separately protected evaluation set. Training-validation folds do not correct earlier selection of cleaning rules using the full dataset.

Quality scores and synthetic stress summaries are descriptive. No deployment calibration, detector generalization study, subgroup uncertainty analysis, or causal treatment-effect estimate was available. Strong predictor association and observed exact equality establish relationships in the sample. The latter remains a high-priority review or blocker by policy. Neither establishes feature lineage. The three public datasets are sensitivity checks at one split seed. Their small sample sizes, fixed corruption pattern, and simple native NaNs do not establish classifier or cleaning-method superiority. No benchmark overfitting was demonstrated, and the evidence is too narrow to rule it out.

An independent timing pass exercises a limited range of parsing sizes and one model-comparison fixture. The extra training-only selection stage runs a second model-family fit and adds real work. The existing serial gate budget is a fixture-specific check. Shared or concurrent modeling workload latency remains unmeasured.

Duplicated split construction, cleanup logic, and script generation across web, SDK, MCP and export make those paths susceptible to divergent behavior. The replay changes reuse the existing pipeline. Broader consolidation depends on agreeing on what each report should measure, especially where the current web flow presents exploratory comparisons.

## 5. Security assessment

The bounded loader, offline defaults, quoted export paths, CSV neutralization, and trusted-peer address handling reduce specific risks. The exact pin scan and static analyzer cover different surfaces. The four-client HTTP marker check exercises ordinary upload isolation within one process. It provides no evidence about authenticated ownership, same-session races, CSRF in the intended browser deployment, multi-worker routing, or lifecycle enforcement under load.

Bandit reported 15 low, five medium, and zero high findings with no files skipped. The medium findings cover external provider URL opening and generated-code execution in fixture gates. Independently running `pip-audit -r constraints-windows-py314.txt --no-deps --disable-pip` against PyPI returned no known vulnerabilities.

Explicit external consultations can expose column names and diagnostic context, and generated narratives can contain unsupported statements. MCP deployment must constrain the process filesystem and the sensitivity of exported fitted values. A trusted proxy must be configured at the ASGI server to retain per-client rate limits behind it.

## 6. Remaining release blockers

1. Establish one validated partition and remediation protocol across web model views, diagnostics, stress comparison, and exported artifacts. Define metric availability for rare classes, one-class holdouts, and invalid regression labels.
2. Verify authenticated ownership, retention, concurrency, request limits, proxy configuration, and filesystem boundaries before hosting sensitive data. Validate output privacy for fitted pipelines and externally generated reports.
3. Verify licensing and dataset redistribution rights before publishing. Run supported dependency floors and hosted CI before claiming reproducibility across environments. Benchmark realistic concurrent workloads before setting performance expectations.

## 7. Final release readiness recommendation

Limit use to a local preview with non-sensitive data and interpret the diagnostics as hypotheses. Defer public beta and sensitive hosted use until the release blockers are resolved.
