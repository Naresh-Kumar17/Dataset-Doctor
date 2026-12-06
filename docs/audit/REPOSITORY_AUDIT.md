# Repository audit

Priority order: preserve the baseline, fix resource limits and schema interpretation, correct scientific claims, then verify public interfaces and release gates.

FastAPI routes and Jinja templates in app/ operate on UUID-keyed in-memory sessions. doctor/ provides CSV loading, profiling, splitting, diagnostic modules, experiment comparison, simulation and export. CLI, SDK and MCP expose core operations.

|ID and severity|Location in original tree|Evidence and impact|Expected behaviour, remedy and verification|
|---|---|---|---|
|A1 High, confirmed|doctor/loader.py:108|A stream with a 100,000-byte limit consumed 7,999,999 bytes before rejection.|Bound reads and test stream position after rejection.|
|A2 Medium, confirmed|doctor/loader.py:159|Delimiter detection requires two separators in the header. Two-column TSV files become one column.|Recognize unquoted delimiters and test both separators and quoted literal headers.|
|A3 High, confirmed|doctor/ai_consultant.py:405|A threshold lookup assigns a production survival percentage without observed deployment outcomes.|Describe qualitative risk and test offline report wording.|
|A4 Medium, confirmed|README.md:156|The generated script imports NumPy, pandas and sklearn despite a dependency-free claim.|List dependencies and distinguish fingerprint verification from reproducibility.|
|A5 High, open limitation|doctor/split.py:135|Random partitioning has no group or time constraint.|Validate datasets requiring these constraints using independently formed partitions. Test repeated entities and chronological order before supporting these designs.|

|Additional ID and severity|Location in original tree|Observed discrepancy|Remedy and check|
|---|---|---|---|
|A6 High, confirmed|doctor/evaluate.py:630|Increasing MAE/RMSE was labeled improved.|Reverse the direction for loss metrics. Exercise both directions.|
|A7 Medium, confirmed|doctor/compare.py:100|Primary verdict used the final metric delta and described a heuristic as statistically significant.|Use the primary delta and descriptive wording. Test metrics moving in opposite directions.|
|A8 High, confirmed|doctor/ai_consultant.py:78|Omitting the provider could select a configured external service.|Default all public entry points to offline. Substitute a failing provider sentinel in a regression test.|
|A9 Medium, confirmed|doctor/ai_consultant.py:145|Missing quality assessment defaulted to a perfect score.|Return unassessed. Test consultation without evidence.|
|A10 High, confirmed|doctor/issues/leakage/detect.py:248|Correlation alone assigned certainty and a critical quality blocker.|Keep the high-priority review, use possible certainty, test a legitimate prior measurement.|
|A11 Medium, confirmed|doctor/simulator.py:329|Narrative asserted mitigation even when mean treated performance was lower.|Report signed measured score differences and both relative drops.|
|A12 Medium, confirmed|doctor/export.py:68|Unescaped output and input paths could break generated Python syntax.|Serialize path literals. Compile generated scripts with quoted filenames.|

## Component map

|Component|Runtime role and audit boundary|
|---|---|
|app/main.py, app/config.py, app/security.py|ASGI entry point, CORS and security middleware, rate limits, filename handling and environment configuration. The app serves static assets locally.|
|app/routes/upload.py, app/session.py|Multipart CSV intake, profile and target selection. UUID sessions keep working and raw frames in process memory. A process restart loses this state, and multi-worker routing needs separate validation.|
|app/routes/issues.py, app/routes/decide.py, app/templates|Server-rendered module pages and interactive JSON requests. Explicit decisions and batch decisions update the session. HTTP tests exercise exports and data transformations.|
|doctor/issues, doctor/quality.py|Six diagnostic domains with detection, advice, fixes and explanations. Quality penalties feed readiness and the offline consultation.|
|doctor/split.py, doctor/evaluate.py, doctor/compare.py, doctor/experiment.py|Partition creation, fold preprocessing and metrics, paired result display and model benchmarking. The simulator separately evaluates synthetic stress.|
|doctor/pipeline.py, doctor/manifest.py, doctor/export.py, doctor/passport.py|Ordered decisions and their fitted parameters, dataset and partition fingerprints, generated Python and report output.|
|doctor/ai_consultant.py, doctor/mcp.py|Offline synthesis or explicitly selected external text generation. The MCP JSON-RPC server uses stdio and accesses local files with the host process privileges.|
|doctor/api.py, doctor/cli.py, doctor/bench.py|Programmatic entry points, CLI and deterministic fixture gates. Gate results are written to a JSON artifact.|
|tests, tools, data/planted, data/samples|Regression fixtures and generated ground truth. The browser smoke test and public-dataset benchmarks run separately from pytest.|

The inspected web data path uses memory and exported files. Database connection-failure testing is inapplicable to that path. Remaining operational validation includes multi-worker deployment, interrupted requests and retention across restarts.

**A13, High, confirmed.** In app/routes/decide.py:744 the leakage endpoint reported success for time or group splitting while the fixer returned an unchanged frame. Both operations now return 422 before recording a decision. Two regression cases check the explanation. Enforcing those split strategies across training and validation remains open.

**A14, High, confirmed dependency finding.** The initial Windows constraints resolved three packages with known advisories. The patched pins, exact rescan and compatibility results are recorded in SECURITY_AUDIT.md and TEST_REPORT.md.

**A15, High, confirmed.** In doctor/experiment.py the best family was previously chosen by maximizing final test metrics. Model-family ranking now uses only an inner validation partition. A regression test changes final labels and checks that reported test scores change while the winner stays fixed.

**A16, High, confirmed.** The multi-model evaluator filtered unseen test labels out of the scored data, potentially reporting metrics on an easier subset. It now rejects the holdout with an explicit error. A regression fixture includes known and unseen test classes.

**A17, Medium, confirmed.** The baseline evaluator treated unsupported task names as regression. Both evaluators now require classification or regression when a task is supplied. Baseline evaluation also checks that both partitions contain the selected target.
