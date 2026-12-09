# Dataset Doctor

[![License: MIT](docs/assets/license-mit.svg)](LICENSE)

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

`app/` serves the FastAPI and Jinja web interface. `doctor/` contains CSV loading, diagnostics, treatment, split and evaluation logic, the SDK, CLI, and MCP interfaces. `data/planted/` contains fixtures with documented expected issues. `docs/` records architecture, prior audits, and research evidence. [Architecture overview](docs/architecture.md)

## Evidence and limitations

- The archived freeze run recorded **379 permanent test passes** and **26 of 27 preserved independent assertions passing**. Remediation evidence records fixes to both critical evaluation-boundary defects. The remaining independent failure is a deterministic XOR proxy detectable only as a joint relationship. Structural flags and provenance still need human review. [Freeze test results](docs/freeze/UPDATED_TEST_RESULTS.json) · [Evaluation boundary report](docs/remediation/EVALUATION_BOUNDARY_REPORT.md)
- The development study archived **182 comparisons**. The estimator-aware and guarded selectors matched outcomes in **25 of 28** development blocks. Superiority remains unverified. [Development archive](docs/effectiveness/IMPLEMENTATION_PROGRESS.md) · [Final development report](docs/freeze/FINAL_DEVELOPMENT_REPORT.md)
- The confirmatory protocol is frozen and **zero confirmatory experiments** are recorded. Independent evaluation under that protocol is the next research step. [Confirmatory protocol](docs/freeze/CONFIRMATORY_PROTOCOL.md)
- Research Mode supports up to 64 observed levels per categorical feature. Use **Exclude feature columns** for high-cardinality identifiers that should stay out of the model.
- This is a local prototype. The manual Linux replay was unexecuted in the recorded validation, so cross-platform replay parity remains unverified. Supported tabular tasks include binary and multiclass classification and regression. Model improvement depends on the data, split, and treatment. [Research limitations](docs/freeze/RESEARCH_LIMITATIONS.md)

## Contributing

Open an issue or pull request with a minimal public or synthetic CSV, the commands you ran, and expected and actual behavior. Install `requirements-dev.txt` alongside runtime dependencies, then run `python -m pytest -q` using the same environment. Use bundled fixtures for examples and keep proposed changes to frozen research materials separate from ordinary bug fixes.

Thanks to project contributors and independent reviewers. The implementation builds on pandas, scikit-learn, imbalanced-learn, FastAPI, and their dependencies.

## License

Dataset Doctor code that Naresh Kumar owns and has the right to license is available under the [MIT License](LICENSE). Third-party components and research sources retain their upstream terms. See the [release licensing notes](FINAL_LAUNCH_REPORT.md#licensing-and-attribution).
