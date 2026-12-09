# 🩺 Dataset Doctor

[![License: MIT](docs/assets/license-mit.svg)](LICENSE)

[Quick start](#quick-start) · [Patient consultation journey](#patient-consultation-journey) · [Architecture](#architecture) · [AI Doctor](#ai-doctor-second-opinion) · [Research Mode](#local-research-mode) · [CLI, SDK, and MCP](#cli-python-sdk-and-mcp) · [Documentation](#documentation)

Dataset Doctor is a local Python web app and toolkit for diagnosing tabular CSV data before training a model. It surfaces missing values, duplicates, mixed types, outliers, class imbalance, and suspicious target associations. You can review the findings, try treatments, compare model metrics, and export your work.

## Quick start

Install Python 3.14 for the Windows configuration used in the recorded audit. Clone the repository and create a virtual environment.

```sh
git clone https://github.com/Naresh-Kumar17/Dataset-Doctor.git
cd Dataset-Doctor
python -m venv .venv
```

On Windows PowerShell, run the virtual environment's Python directly.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints-windows-py314.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On macOS or Linux, install the standard requirements and run the server with the environment's Python. See the platform validation limits below.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [Dataset Doctor on localhost](http://127.0.0.1:8000/). Choose **Customer Churn** for a bundled sample with a planted leak, or upload a CSV and lock its target column. Open **Quality Assessment**, inspect the leakage finding, and review the suggested treatment before applying it. The consultation defaults to **Offline**, a built-in rule-based summary. Local diagnostics, treatments, and evaluation work without an AI API key after installation.

For a minimal CLI example, use the environment's Python from the repository root.

```sh
python -m doctor audit data/planted/leakage.csv --target target
```

To print the offline consultation in a Windows terminal or redirected output, use UTF-8 mode.

```sh
python -X utf8 -m doctor consult data/planted/leakage.csv --target target --provider offline
```

## Workflows and exports

- **Exploratory Mode** profiles the full upload and lets you inspect issues, apply treatments, and compare models. Its core supervised evaluator derives partitions from the original data and fits supported transformations on the training side. Treat model comparisons after full-data exploration as exploratory.
- **Research Mode** uses fresh data and a separate local workflow. Create an experiment, explore development folds, freeze a configuration, score the outer holdout once, and export its recorded result. Set `DATASET_DOCTOR_RESEARCH_WEB=1` before starting the loopback server and open [Local Research Mode](http://127.0.0.1:8000/research/). The CLI entry point is `python -m doctor research --help`. Keep the SQLite database, experiment token, and exports private. [Research lifecycle](docs/research/EXPERIMENT_LIFECYCLE.md)
- **Model metrics** depend on the task. For classification, balanced accuracy averages recall across classes, and F1 combines precision and recall. For regression, error metrics such as MAE summarize prediction error in target units. Compare metrics on the same split and consider where errors matter for your task.
- **Cleaning replay** exports `reproduce.py`. Place the original CSV beside it as `raw_data.csv` and run `python reproduce.py` from that folder to write `cleaned_data.csv`.
- **Core experiment replay** uses the JSON manifest from **Export Core Experiment** in the pipeline screen. Use the original CSV and matching dependencies with `python -m doctor.export experiment.json dataset.csv replay`. Research Mode has its own manifest and replay flow. [API and replay reference](docs/api.md)
- **Other interfaces** include the `DatasetDoctor` Python SDK, command-line tools, and an MCP server over stdio. [Integration guide](docs/integrations.md)

## Architecture

### Patient consultation journey

```mermaid
flowchart LR
    A["1. Patient intake<br/>Upload and lock target"] --> B["2. Health score<br/>Diagnose and request a second opinion"]
    B --> C["3. Treatment plan<br/>Review and apply repairs"]
    C --> D["4. Model evaluation<br/>Compare metrics and export"]
    style A fill:#FFD93D,color:#151515,stroke:#151515
    style B fill:#FF6B9D,color:#151515,stroke:#151515
    style C fill:#6BCBFF,color:#151515,stroke:#151515
    style D fill:#7CFFB2,color:#151515,stroke:#151515
```

1. **Patient intake and schema lock.** Upload a CSV or load a sample, review the inferred types, and select a target for classification or regression. The app also supports unsupervised cleaning.
2. **Health score and second opinion.** The quality dashboard combines six diagnostic domains into a score and readiness summary. Inspect the affected columns and the evidence behind each finding.
3. **Treatment plan.** Review the decision cards, accept or override suggested repairs, and inspect the recorded steps. Supported advisors can compare candidates on development folds when the data and split permit it.
4. **Model evaluation.** Compare baseline and treated results, inspect train and test gaps and subgroup errors, and export the cleaning steps or a replayable experiment.

### Code and evaluation boundaries

| Layer | Implementation |
| --- | --- |
| Web interface | `app/` contains the FastAPI routes, Jinja templates, static styles, and exploratory upload sessions. |
| Intake and profiling | `doctor/loader.py` reads CSVs and validates record widths. `doctor/profile.py` summarizes the dataset for intake and target selection. |
| Diagnostic labs | `doctor/issues/` covers missing values, duplicates, types, outliers, imbalance, and leakage. `doctor/quality.py` combines findings into the quality assessment. |
| Treatment and model comparison | `doctor/pipeline.py` records and applies decisions. `doctor/split.py` and `doctor/evaluate.py` build partitions and run supervised evaluation. `doctor/compare.py` and `doctor/explainability.py` support model comparison and interpretation. |
| Reproducibility | `doctor/export.py` and `doctor/manifest.py` support cleaning and core experiment export. `doctor/research.py` and `doctor/research_evaluation.py` implement the separate, persistent Research Mode workflow. |
| Interfaces and fixtures | `doctor/api.py`, `doctor/cli.py`, and `doctor/mcp.py` expose the toolkit programmatically. `data/planted/` pairs synthetic CSVs with expected findings. |

The core supervised evaluator creates partitions from the original data and fits supported preprocessing inside training folds. Group-aware and chronological splits are available when the data includes an appropriate entity or timestamp field. Exploratory browsing and cleaning can inspect the full CSV, so use fresh data for a confirmatory run. Leakage flags call for a review of how and when the feature was collected. [Architecture overview](docs/architecture.md) · [Evaluation boundaries](docs/remediation/EVALUATION_BOUNDARY_REPORT.md)

### AI Doctor second opinion

Open **Quality Assessment** to get a rule-based offline summary, copy the consultation as Markdown, or download the Medical Passport PDF. Optional Gemini and OpenAI-compatible providers can receive feature and target names, counts, and aggregate diagnostic status. Provider output is advisory. Research Mode runs locally without provider calls. [Provider data policy](docs/research/PROVIDER_DATA_POLICY.md)

### Local Research Mode

Research Mode stores experiments in local SQLite. It records the split, explores development folds, freezes the selected configuration, and scores a fresh holdout once. If a scoring worker stops unexpectedly, the attempt remains visible and blocks silent re-scoring. The default selector takes the highest mean development score. The experimental guarded selector keeps the reference policy when paired gains are small or inconsistent. [Research architecture](docs/research/RESEARCH_MODE_ARCHITECTURE.md) · [Experiment lifecycle](docs/research/EXPERIMENT_LIFECYCLE.md)

## CLI, Python SDK, and MCP

```sh
python -m doctor profile data/samples/accident.csv --target severe_accident
python -m doctor evaluate data/samples/accident.csv --target severe_accident --fast
python -m doctor research --help
```

```python
from doctor import DatasetDoctor

doctor = DatasetDoctor.from_csv("data/samples/accident.csv", target="severe_accident")
audit = doctor.audit()
print(audit.quality_score, audit.can_train)
doctor.auto_remediate()
doctor.export_script("reproduce.py")
```

Start the local MCP server with `python -m doctor mcp` from the configured checkout. Its seven tools cover CSV loading, quality audits, recommendations, remediation, baseline evaluation, cleaning export, and consultation. [MCP connection guide](docs/mcp%20connection.md)

## Evidence and limitations

The bundled synthetic accident-severity example shows a metric trade-off on one split. Class weighting raised severe-event recall from **0.217 to 0.400**, while overall accuracy fell from **0.870 to 0.838**. [Phase 0 gate results](docs/gate_log.md)

- The archived freeze run recorded **379 permanent test passes** and **26 of 27 preserved independent assertions passing**. Remediation evidence records fixes to both critical evaluation-boundary defects. The remaining independent failure is a deterministic XOR proxy detectable only as a joint relationship. Structural flags and provenance still need human review. [Freeze test results](docs/freeze/UPDATED_TEST_RESULTS.json) · [Evaluation boundary report](docs/remediation/EVALUATION_BOUNDARY_REPORT.md)
- The development study archived **182 comparisons**. The estimator-aware and guarded selectors matched outcomes in **25 of 28** development blocks. Superiority remains unverified. [Development archive](docs/effectiveness/IMPLEMENTATION_PROGRESS.md) · [Final development report](docs/freeze/FINAL_DEVELOPMENT_REPORT.md)
- The confirmatory protocol is frozen and **zero confirmatory experiments** are recorded. Independent evaluation under that protocol is the next research step. [Confirmatory protocol](docs/freeze/CONFIRMATORY_PROTOCOL.md)
- Research Mode supports up to 64 observed levels per categorical feature. Use **Exclude feature columns** for high-cardinality identifiers that should stay out of the model.
- This is a local prototype. The manual Linux replay was unexecuted in the recorded validation, so cross-platform replay parity remains unverified. Supported tabular tasks include binary and multiclass classification and regression. Model improvement depends on the data, split, and treatment. [Research limitations](docs/freeze/RESEARCH_LIMITATIONS.md)

## Documentation

| Topic | Reference |
| --- | --- |
| Setup and integration | [Setup](docs/SETUP.md) · [API and SDK](docs/api.md) · [MCP](docs/mcp%20connection.md) |
| Design and architecture | [Design](docs/DESIGN.md) · [Architecture](docs/architecture.md) · [Implementation](docs/IMPLEMENTATION.md) |
| Security and prior checks | [Authentication and security](docs/authentication%20and%20security.md) · [Audits](docs/audit/) · [Remediation](docs/remediation/) |
| Research | [Research architecture](docs/research/RESEARCH_MODE_ARCHITECTURE.md) · [Treatment selection study](docs/effectiveness/TREATMENT_SELECTION_ANALYSIS.md) · [Independent handoff](docs/freeze/INDEPENDENT_BENCHMARK_GUIDE.md) |

## Contributing

Open an issue or pull request with a minimal public or synthetic CSV, the commands you ran, and expected and actual behavior. Install `requirements-dev.txt` alongside runtime dependencies, then run `python -m pytest -q` using the same environment. Use bundled fixtures for examples and keep proposed changes to frozen research materials separate from ordinary bug fixes.

Thanks to project contributors and independent reviewers. The implementation builds on pandas, scikit-learn, imbalanced-learn, FastAPI, and their dependencies.

## License

Dataset Doctor code that Naresh Kumar owns and has the right to license is available under the [MIT License](LICENSE). Third-party components and research sources retain their upstream terms. See the [release licensing notes](FINAL_LAUNCH_REPORT.md#licensing-and-attribution).
