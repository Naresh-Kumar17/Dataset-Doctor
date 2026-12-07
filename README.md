# 🩺 Dataset Doctor

**Diagnose tabular data, compare repairs, and replay a model evaluation.**

[Quick start](#quick-start) · [Choose a workflow](#choose-a-workflow) · [AI Doctor](#ai-doctor-second-opinion) · [Research Mode](#research-mode) · [Results](#results) · [Documentation](#documentation)

Dataset Doctor profiles CSVs for missing values, duplicates, inconsistent types, outliers, class imbalance, and possible target leakage. You can review suggested repairs, compare models, and save a cleaning script or an experiment manifest for replay.

## Quick start

From the repository root, create a virtual environment with Python 3.14 and activate it.

<details open>
<summary>Windows PowerShell</summary>

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c constraints-windows-py314.txt
```

</details>

<details>
<summary>macOS or Linux</summary>

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

These setup commands use the general requirements. Cross-platform experiment replay remains unverified.

</details>

Start the web app and choose **Load Accident Dataset** to try the bundled sample, or upload your own CSV.

```console
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

[Open the local workspace](http://127.0.0.1:8000/)

## Choose a workflow

| If you want to… | Start here |
| --- | --- |
| Inspect data, accept or override repairs, and compare models | **Exploratory Mode** in the local web workspace |
| Freeze a treatment policy and score a fresh holdout once | [Research Mode](#research-mode) |
| Automate profiling, leakage checks, or cleaning exports | [CLI, Python SDK, or MCP](#cli-python-and-mcp) |

```mermaid
flowchart LR
    A["Load CSV"] --> B["Profile and diagnose"]
    B --> C["Review candidate repairs"]
    C --> D["Compare metrics"]
    D --> E["Export cleaning steps or replay evidence"]
    style A fill:#6BCBFF,color:#151515,stroke:#151515
    style B fill:#FFD93D,color:#151515,stroke:#151515
    style C fill:#FFD93D,color:#151515,stroke:#151515
    style D fill:#FF9BBC,color:#151515,stroke:#151515
    style E fill:#7CFFB2,color:#151515,stroke:#151515
```

> [!IMPORTANT]
> Exploratory Mode can profile the full upload. Use fresh data for confirmatory evaluation. When Research Mode is enabled, an exploratory upload of the same dataset through the web app removes its confirmatory eligibility in the shared store.

<details>
<summary>What does a leakage flag mean?</summary>

A flag identifies a structural relationship or a feature that may be unavailable at prediction time. An exact copy of the target is easy to spot. A feature that looks predictive might be legitimate, and a joint-only proxy can go undetected. Confirm when and how the feature was collected before acting on the flag. [Provenance design](docs/research/PROVENANCE_DESIGN.md)

</details>

## AI Doctor second opinion

![AI Doctor consultation card showing an offline diagnostic report for the bundled leakage sample](docs/assets/ai_doctor_preview.png)

Open **Quality Assessment** after loading the bundled Leakage sample to see the consultation card. It summarizes diagnostic findings and suggests next steps.

<details>
<summary>Which data can an external provider receive?</summary>

The offline option is the default. If you select an external provider, feature names, the target name, counts, and aggregate diagnostic status may leave the application. Provider output is advisory. Research Mode runs locally without provider calls. [Provider data policy](docs/research/PROVIDER_DATA_POLICY.md)

</details>

## Research Mode

Research Mode compares candidates on development folds, freezes the selected configuration, and scores the outer holdout once. The SQLite store retains split identities, fit traces, evaluation attempts, and final results. A crash leaves a visible attempt and blocks silent re-scoring.

<details>
<summary>Open Research Mode in the browser</summary>

**PowerShell**

```powershell
$env:DATASET_DOCTOR_RESEARCH_WEB = "1"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**macOS or Linux shell**

```bash
DATASET_DOCTOR_RESEARCH_WEB=1 python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [the local Research workspace](http://127.0.0.1:8000/research/). Keep the experiment token, SQLite database, and exported results private.

</details>

<details>
<summary>Use Research Mode from the terminal or Python</summary>

```console
python -m doctor research --help
python -m doctor research create --help
```

Python clients can import `ResearchStore` and `ResearchConfig` from `doctor.research`. The default selector chooses the highest mean development score. The optional `--selector guarded` keeps a reference policy when paired gains are small or inconsistent.

See the [Research Mode architecture](docs/research/RESEARCH_MODE_ARCHITECTURE.md), [experiment lifecycle](docs/research/EXPERIMENT_LIFECYCLE.md), and [independent benchmark handoff](docs/freeze/INDEPENDENT_BENCHMARK_GUIDE.md).

</details>

## CLI, Python, and MCP

<details open>
<summary>CLI · Profile and evaluate the bundled CSV</summary>

```console
python -m doctor profile data/samples/accident.csv --target severe_accident
python -m doctor evaluate data/samples/accident.csv --target severe_accident --fast
```

Run `python -m doctor --help` for audit, leakage checks, consultation, benchmark gates, and research commands. Evaluation also supports `--group-column` and `--time-column` for datasets with an entity or timestamp field.

</details>

<details>
<summary>Python SDK · Audit and export cleaning steps</summary>

```python
from doctor import DatasetDoctor

doctor = DatasetDoctor.from_csv("data/samples/accident.csv", target="severe_accident")
audit = doctor.audit()
print(audit.quality_score, audit.can_train)

doctor.auto_remediate()
doctor.export_script("reproduce.py")
```

For core model replay, use `doctor.export_experiment("experiment.json")` and run `python -m doctor.export experiment.json data/samples/accident.csv replay` in the recorded environment. Research Mode exports a separate manifest with lifecycle evidence. [Export validation](docs/remediation/EXPORT_VALIDATION_REPORT.md)

</details>

<details>
<summary>MCP · Connect a local assistant</summary>

Configure your MCP client to run this command from the Dataset Doctor checkout with the environment where its dependencies are installed.

```json
{
  "mcpServers": {
    "dataset-doctor": {
      "command": "python",
      "args": ["-m", "doctor", "mcp"]
    }
  }
}
```

Tools cover CSV loading, quality audit, recommendations, remediation, baseline evaluation, cleaning export, and consultation. [MCP connection guide](docs/mcp%20connection.md)

</details>

## Results

The bundled accident-severity example illustrates a real trade-off. On one held-out split, class weighting raised severe-event recall from **0.217 to 0.400** while accuracy fell from **0.870 to 0.838**. [Benchmark report](docs/audit/BENCHMARK_REPORT.md)

The estimator-aware baseline matched guarded selection in **25 of 28** development blocks at substantially lower selection cost. The guarded selector helped in three linear-model blocks. Independent confirmatory outcomes and Linux replay are still pending. [Final development report](docs/freeze/FINAL_DEVELOPMENT_REPORT.md)

<details>
<summary>Run the checks locally</summary>

```console
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m doctor bench --all
```

[Recorded test evidence](docs/freeze/UPDATED_TEST_RESULTS.json) · [Research limitations](docs/freeze/RESEARCH_LIMITATIONS.md)

</details>

## Documentation

| Topic | Reference |
| --- | --- |
| Local setup and API | [Setup](docs/SETUP.md) · [API and SDK](docs/api.md) |
| Architecture and security | [Architecture](docs/architecture.md) · [Authentication and security](docs/authentication%20and%20security.md) |
| Audit and remediation | [Audit reports](docs/audit/) · [Remediation reports](docs/remediation/) |
| Evaluation research | [Research Mode](docs/research/RESEARCH_MODE_ARCHITECTURE.md) · [Treatment selection study](docs/effectiveness/TREATMENT_SELECTION_ANALYSIS.md) |
| Confirmatory experiment | [Frozen protocol](docs/freeze/CONFIRMATORY_PROTOCOL.md) · [Independent handoff](docs/freeze/INDEPENDENT_BENCHMARK_GUIDE.md) |
