# 🩺 Dataset Doctor

<div align="center">

```
 _____         _                       _     ____             _               
|  __ \       | |                     | |   |  _ \           | |              
| |  | |  __ _| |_  __ _  ___   ___  | |_  | | | | ___   ___| |_  ___   _ __ 
| |  | | / _` | __|/ _` |/ __| / _ \ | __| | | | |/ _ \ / __| __|/ _ \ | '__|
| |__| || (_| | |_| (_| |\__ \|  __/ | |_  | |_| | (_) | (__| |_| (_) || |   
|_____/  \__,_|\__|\__,_||___/ \___|  \__| |____/ \___/ \___|\__|\___/ |_|   
```

### *Tabular Data Diagnostics, Remediation, and Model Evaluation*

[![Live Demo](https://img.shields.io/badge/Demo-Live%20on%20Render-00E599?style=for-the-badge&logo=render&logoColor=000)](https://dataset-doctor-8c7b.onrender.com/)
[![AI Doctor Powered](https://img.shields.io/badge/AI%20Doctor-Gemini%20%7C%20OpenAI%20%7C%20Offline-B197FC?style=for-the-badge&logo=openai&logoColor=000)](#-autonomous-ai-doctor-second-opinion)
[![MCP Server](https://img.shields.io/badge/MCP%20Server-7%20Tools%20Ready-6BCBFF?style=for-the-badge&logo=anthropic&logoColor=000)](#-model-context-protocol-mcp-server)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-FF6B9D?style=for-the-badge&logo=python&logoColor=000)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-gray?style=for-the-badge)](LICENSE)

<p align="center">
  <b>Ingest raw tabular data. Diagnose silent data traps. Request an advisory second opinion, compare candidate repairs on development data, and evaluate recorded decisions on a holdout.</b>
</p>

<p align="center">
  <a href="https://dataset-doctor-8c7b.onrender.com/demo"><kbd>🚀 1-Click Instant Demo</kbd></a> •
  <a href="#-the-4-step-patient-consultation-journey"><kbd>🩺 Patient Journey</kbd></a> •
  <a href="#-autonomous-ai-doctor-second-opinion"><kbd>🧠 AI Doctor</kbd></a> •
  <a href="#-the-non-negotiable-invariant"><kbd>🔒 Safety Invariant</kbd></a> •
  <a href="#-core-architecture--capabilities"><kbd>⚡ Capabilities</kbd></a> •
  <a href="#-model-context-protocol-mcp-server"><kbd>🤖 MCP Server</kbd></a> •
  <a href="#-quick-start"><kbd>⚡ Quick Start</kbd></a>
</p>

</div>

---

> [!IMPORTANT]
> ### 🔒 Evaluation boundaries
> **The #1 cause of machine learning production failure is data leakage during preprocessing.**  
> Most automated tools oversample, impute, or normalize before splitting—fabricating artificial 99% accuracy in Jupyter notebooks that instantly crashes in production.  
> For core supervised evaluation, Dataset Doctor constructs the split from the original frame, fits preprocessing inside each training fold, and preserves held-out row identities and target values. Candidate scoring depends on the advisor, selected split, and available data. The web preview is for exploration.

---

## ⚡ Why Dataset Doctor? (The Contrast)

| Data Preparation Step | ❌ The Dangerous Status Quo | ✅ Dataset Doctor Workflow |
| :--- | :--- | :--- |
| **Data Splitting** | Oversample or impute first, split later *(Catastrophic Leakage)* | 🔒 **Split First**: The core evaluator fits transformations inside the training folds and scores a separate holdout. |
| **Data Leakage** | Target copies and post-event features left undetected | 🩺 **Leakage Scanner**: Detects clones, scalar derivatives, inverted targets & index leaks |
| **Missing Values** | Silently fill with column mean, distorting variances & distributions | 💡 **Evidence-Backed**: Compares median, drop, indicator via 5-fold CV on train folds |
| **Class Imbalance** | Blind SMOTE before split *(Fabricates 99% fake recall)* | 📊 **Train-Only Resampling**: Balanced weighting & fold-safe SMOTE on training partition |
| **Accuracy Illusion** | 95% nominal accuracy celebrated while minority recall is 0% | ⚠️ **Accuracy Guard**: Enforces Balanced Accuracy, F1, and PR-AUC on imbalanced targets |
| **AI Reasoning** | Black-box heuristic rules without business or domain context | 🧠 **AI Doctor Second Opinion**: Semantic leakage reasoning via Gemini, OpenAI, or local offline |
| **Agent Safety** | AI coding agents drop or snoop test rows during auto-cleaning | 🛡️ **MCP Safety Contract**: The MCP server guards supported remediation operations and checks partition fingerprints. |
| **Code Reproducibility** | Black-box pickle files you cannot inspect, verify, or audit | 💾 **Dataset fingerprints**: Standalone `reproduce.py` with SHA-256 experiment manifest |

---

## 🩺 The 4-Step Patient Consultation Journey

Dataset Doctor frames tabular data preparation through an intuitive, structured clinical consultation:

```mermaid
flowchart LR
    %% Styling
    classDef yellow fill:#FFD93D,stroke:#000,stroke-width:2px,font-weight:bold,color:#000;
    classDef green fill:#7CFFB2,stroke:#000,stroke-width:2px,font-weight:bold,color:#000;
    classDef pink fill:#FF6B9D,stroke:#000,stroke-width:2px,font-weight:bold,color:#000;
    classDef blue fill:#6BCBFF,stroke:#000,stroke-width:2px,font-weight:bold,color:#000;

    A["1. Patient Intake<br/>& Schema Lock"]:::yellow --> B["2. Health Score<br/>& AI Second Opinion"]:::pink
    B --> C["3. Surgical Treatment<br/>& Pipeline Recipe"]:::blue
    C --> D["4. Model Lift<br/>& Full Recovery"]:::green
```

1. **Step 1: Patient Intake & Schema Lock (`/profile`)**
   - Ingest raw CSV data, infer data types, isolate constant/ID columns, and lock the target column.
   - Supervised evaluation derives its partitions from the original data. The web cleaning preview can inspect the full upload.
2. **Step 2: Health Score & AI Second Opinion (`/module/quality_assessment`)**
   - 6-domain audit (Nulls, Duplicates, Types, Outliers, Imbalance, Leakage) aggregated into an evidence-weighted **Data Quality Score (0–100)** and Training Readiness Gate.
   - Autonomous **AI Doctor Second Opinion** scans semantic feature names, summarizes diagnostic risk, and generates a formal **Physician's Discharge Summary Letter**.
3. **Step 3: Surgical Treatment Plan (`/module/pipeline`)**
   - Evidence-backed recommendations tested via 5-fold CV strictly on training data.
   - Interactive decision cards let you accept, override, or customize repairs.
   - Assembles an automated 10-step causal pipeline and exports a self-contained `reproduce.py` script.
4. **Step 4: Model Gains & Recovery (`/module/multi_model`)**
   - Benchmarks classifiers (Linear, Tree, Random Forest, HistGradientBoosting) across raw vs. treated data on the locked test partition.
   - Flags generalization gaps, over-fitting, and accuracy illusions with subgroup error slicing.

---

## 🧠 Autonomous AI Doctor: Second Opinion Agent

Most data tools only compute statistics. Dataset Doctor features an autonomous **Machine Learning Physician** (`doctor/ai_consultant.py`) that reads between the lines to diagnose hidden pathologies:

<div align="center">
  <img src="https://raw.githubusercontent.com/Naresh-Kumar17/Dataset-Doctor/main/docs/assets/ai_doctor_preview.png" alt="AI Doctor Consultation Card" width="900" onerror="this.style.display='none'"/>
</div>

* **Semantic Leakage Audit**: Algorithms only see numbers, but the AI Doctor understands business vocabulary. If a column is named `payout_amount` or `settlement_date` in an insurance claim dataset, the AI Doctor flags it as post-event leakage that cannot exist at quote time.
* **Production risk indicator**: Reports a qualitative category based on quality score thresholds and critical blockers.
* **Subgroup Fairness & Bias Diagnosis**: Dissects minority class prevalence and warns when superficial accuracy masks catastrophic failure on sensitive subgroups.
* **Physician's Discharge Summary**: Generates a formal, clinical Markdown letter complete with clinical impressions, critical pathologies, and an ordered 5-step surgical prescription.
* **Tri-Engine Flexibility**:
  * 🟢 **Built-In Offline Expert Synthesizer**: Runs 100% locally with zero API keys or external dependencies.
  * 🟣 **Google Gemini 1.5 Flash / 2.5 Flash**: Real-time generative reasoning when `GEMINI_API_KEY` is present.
  * 🔵 **OpenAI GPT-4o-mini / Local Ollama**: Works with OpenAI or any OpenAI-compatible local LLM endpoint.

---

## ⚡ Core Architecture & Capabilities

<table>
<tr>
<td width="50%" valign="top">

### 🔬 1. Six Diagnostic Laboratories
* **Null Pathology**: Catches true `NaN`, hidden string tokens (`?`, `N/A`, `null`), and numeric sentinels (`-999`, `9999`).
* **Deduplication Lab**: Isolates exact duplicates, ID collisions, and conflicting target label pairs.
* **Type Surgery**: Converts numbers stored as text/currency, parses ambiguous dates (`DD/MM` vs `MM/DD`), and normalizes booleans.
* **Outlier Clinic**: Detects domain-impossible boundaries (`age < 0`), order-of-magnitude unit jumps, and robust MAD limits.
* **Class Imbalance**: Detects severe class ratios and fires the Accuracy Paradox guard when minority prevalence $<20\%$.
* **Leakage Diagnostics**: Scans for direct clones, scalar derivatives, inverted labels, and index/sequence leaks.

</td>
<td width="50%" valign="top">

### 💡 2. Evidence-Backed Remediation
* **Advisor validation**: Supported candidates can be scored on development folds when the data and split permit a reliable comparison.
* **Simplicity Tie-Breaker**: When candidate score deltas are within cross-validation noise variance, simpler non-destructive methods are chosen.
* **Rare-Class Protection**: Protects extreme feature values in minority target classes from harmful row-dropping.
* **Causal Ordering**: Enforces mathematically proven pipeline execution: `Types ➔ Nulls ➔ Duplicates ➔ Outliers ➔ Imbalance ➔ Leakage`.
* **Train-side fit**: The core evaluator fits transformations on the training rows of each fold and checks held-out targets and row alignment.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📈 3. Multi-Model Benchmarking & Slicing
* **Locked Test Evaluation**: Compares Logistic Regression, Decision Tree, Random Forest, and HistGradientBoosting against untouched test data.
* **Multi-Metric Matrix**: Accuracy, Balanced Accuracy, Precision, Recall, F1-Score, and PR-AUC.
* **Overfitting Guard**: Measures and flags generalization gaps between train and test performance.
* **Subgroup Error Slicing**: Identifies feature slices where error rates are $> 1.5\times$ average (blind spots).
* **Feature Pruning Advisor**: Compares validation permutation importance against native impurity importance to advise pruning uninformative features.

</td>
<td width="50%" valign="top">

### 💾 4. Reproducing and verifying a run
* **Cleaning export** replays recorded cleaning steps. The web script uses `raw_data.csv` and writes `cleaned_data.csv`.
* **Core experiment export** records row positions, dataset and transformation fingerprints, split configuration, decisions, model settings, dependencies, predictions and metrics. Export from `DatasetDoctor.export_experiment("experiment.json")` or `POST /api/experiment/export`. Replay a CSV in the recorded environment with `python -m doctor.export experiment.json dataset.csv replay`.
* The web dashboards support exploratory analysis. For an SDK confirmatory workflow, use `evaluate(purpose="exploratory")` during iteration and request `evaluate(purpose="final")` once. Keep outer rows private in your own workflow.
* Group and chronology modes require complete group IDs or valid timestamps. The scanner reports detectable structural associations and can use caller-provided feature provenance. Joint-only proxies may go undetected. Binary classification, multiclass classification and regression are supported tabular tasks. Dedicated forecasting, multilabel and survival evaluation are outside this workflow.

</td>
</tr>
</table>

---

## 🤖 Model Context Protocol (MCP) Server

Dataset Doctor exposes a native **Model Context Protocol (MCP)** server (`doctor/mcp.py`), allowing autonomous AI coding assistants (Claude Desktop, Cursor, Antigravity, Cline) to diagnose and repair tabular datasets over JSON-RPC 2.0 stdio:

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

### Available MCP Tools:

| MCP Tool Name | Description | Safety Guardrail |
| :--- | :--- | :--- |
| `doctor_load_dataset` | Loads CSV and records train/test partitions | Test partition fingerprint recorded |
| `doctor_audit_quality` | Evaluates 6-domain risk matrix and returns 0–100 Health Score | Read-only analysis |
| `doctor_get_recommendations`| Returns 5-fold CV repair advice for any target column | Strict CV evaluation on train folds |
| `doctor_apply_remediation` | Fits transformer on train and updates active pipeline | **Agent Safety Contract**: Blocks test row dropping |
| `doctor_evaluate_baseline` | Evaluates model performance against locked test partition | Partition checks apply to the baseline tool |
| `doctor_export_reproduce` | Exports standalone `reproduce.py` and SHA-256 manifest | Cleaning replay and recorded data fingerprints |
| `doctor_ai_consultation` | Requests AI Doctor second opinion & clinical discharge letter | Read-only autonomous reasoning |

> MCP applies application-level checks to supported remediation operations. For hosted use, enforce dataset ownership and isolation in the deployment.

---

## 💻 Headless Python SDK & Terminal CLI

Dataset Doctor is built for notebook, script, terminal, and CI/CD automation with zero web dependencies:

### 🐍 Python SDK
```python
from doctor import DatasetDoctor

# Ingest and lock test partition
doc = DatasetDoctor.from_csv("data/customer_churn.csv", target="churn")

# Run 6-domain audit & readiness gate
audit = doc.audit()
print(f"Health Score: {audit.quality_score}/100 | Ready: {audit.can_train}")

# Obtain AI Doctor's second opinion
consultation = doc.ai_consult(provider="auto")
print(f"Patient Status: {consultation.patient_status}")
print(f"Survival Forecast: {consultation.survival_forecast}")

# Check for data leakage in seconds
leaks = doc.check_leakage()
for leak in leaks:
    print(f"Leak Alert: {leak.column} ({leak.severity}) -> {leak.description}")

# Fit evidence-backed pipeline & export standalone script
doc.auto_remediate()
doc.export_script("reproduce.py")
```

### 💻 Terminal CLI
```bash
# Profile dataset schema and column types
$ doctor profile data/train.csv --target churn

# Run full clinical audit (strict mode exits code 1 if blocked)
$ doctor audit data/train.csv --target churn --out report.json --strict

# Request AI Doctor clinical discharge letter directly in the terminal
$ doctor consult data/train.csv --target churn [--provider gemini] [--out discharge.md]

# Check for data leakage in CI/CD pipelines (fails build on critical leaks)
$ doctor check-leaks data/train.csv --target churn --strict

# Keep each customer in one partition
$ doctor evaluate data/train.csv --target churn --group-column customer_id

# Hold out the latest observations
$ doctor evaluate data/train.csv --target churn --time-column observed_at

# Run all automated diagnostic benchmark gates
$ doctor bench --all

# Launch the native MCP server for AI coding agents
$ doctor mcp
```

Grouped classification uses class-aware folds within the training partition. The evaluator reduces the
fold count when needed and reports an error if it cannot form at least two group-disjoint validation
folds containing every class. The requested holdout fraction applies to groups.

---

## 🔬 Empirical Proof: The Accident Severity Benchmark

The bundled example compares oversampling order and class weighting on a single UK Road Accident Severity sample and split.

| Preprocessing Workflow | Nominal Accuracy | Severe Recall | Severe F1 | Ground-Truth Finding |
| :--- | :---: | :---: | :---: | :--- |
| ❌ **Oversample Before Split** *(Common Mistake)* | 0.9574 | **0.9941** | 0.9589 | 🚨 **Dangerous Illusion**: Synthetic duplicates leaked into test folds. 99% recall was fabricated! |
| 🔍 **Split First, Raw Data** *(Honest Baseline)* | 0.8700 | 0.2167 | 0.3333 | 📉 **Real Baseline**: 87% accuracy is misleading. The raw model misses **78% of severe accidents**! |
| ✅ **Split First, Class Weights** *(Dataset Doctor)* | 0.8375 | **0.4000** | **0.4248** | 🎯 **Genuine Improvement**: Minority recall rose from 0.2167 to 0.4000 for this split, while accuracy fell. No synthetic rows were used for class weighting. |
| ✅ **Split First, Resample Train Only** *(Dataset Doctor)* | 0.8500 | **0.3167** | **0.3878** | 🛡️ **Clean Resampling**: Oversampling kept strictly inside training folds. Test set distribution is 100% untouched. |

---

## Automated test bench

Run `python -m doctor bench --all` to check the bundled planted fixtures. See the [remediation test results](docs/remediation/REGRESSION_TEST_RESULTS.json) for the tested tree and environment.
## ⚡ Quick Start

### 🌐 Instant 1-Click Guest Demo
👉 **[Launch Live Demo on Render](https://dataset-doctor-8c7b.onrender.com/demo)** *(Zero login or credentials required)*

### 💻 Local Installation

```bash
# 1. Clone the repository
git clone https://github.com/Naresh-Kumar17/Dataset-Doctor.git
cd Dataset-Doctor

# 2. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start local development server
uvicorn app.main:app --reload --port 8000
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

### 🧪 Run Test Suite
```bash
# Run pytest
python -m pytest

# Run the 20 automated diagnostic benchmark gates
python -m doctor.bench --all
```

---

## 📚 Documentation Index

All architectural specifications, security hardening guides, and developer documentation are located in [`docs/`](docs/):

| Document | Purpose & Scope |
| :--- | :--- |
| 📖 [PRD.md](docs/PRD.md) | Product Requirements Document: The 4 Defining Capabilities & specifications |
| 🛠️ [IMPLEMENTATION.md](docs/IMPLEMENTATION.md) | Phased Implementation Roadmap, gate checklists, and pipeline ordering |
| 🏗️ [architecture.md](docs/architecture.md) | System architecture, subsystem breakdowns, and data flow diagrams |
| 🔌 [api.md](docs/api.md) | Python Core SDK reference, FastAPI REST endpoints, and CLI commands |
| 🎨 [DESIGN.md](docs/DESIGN.md) | Neo-Brutalist design tokens, screen wireframes, and UX guidelines |
| 🔒 [authentication and security.md](docs/authentication%20and%20security.md) | Local-first security, upload streaming, rate limiting, and privacy |
| 🤖 [mcp connection.md](docs/mcp%20connection.md) | Model Context Protocol server tools, schemas, and IDE connection configs |
| 📜 [gate_log.md](docs/gate_log.md) | Historical audit log of all 20 benchmark gate passes |

---

## 📦 Tech Stack

- **Core Analytics**: Python 3.11+, `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `scipy`
- **AI Physician Layer**: Google Gemini REST API, OpenAI-compatible API, Built-in Offline Expert Rule Synthesizer
- **Web Application**: `FastAPI`, `Uvicorn`, `Jinja2`, `HTTPX`
- **Styling**: Pure Neo-Brutalism (Handcrafted CSS tokens, zero heavy framework dependencies, server-rendered pages)
- **Protocol**: Model Context Protocol (MCP) JSON-RPC 2.0 stdio server
- **Quality Assurance**: pytest and the CLI benchmark gates

---

## 📄 License

Distributed under the [MIT License](LICENSE).

### Reproducing the Windows audit

On Windows x64 with CPython 3.14, install the audited versions in a virtual environment:

```sh
python -m pip install -r requirements.txt -c constraints-windows-py314.txt
python -m pytest -q
python -m tools.audit_benchmark
```

The original requirements-based installation remains available. The audit reports in [docs/audit](docs/audit/) describe the evaluation design, benchmark inputs, measured results, security findings and outstanding release conditions.

## Local Research Mode

Use the exploratory workspace to investigate data and treatments. For a fresh confirmatory holdout, use the separate Research Mode workflow. It freezes a bounded training-side policy search, scores the outer partition once, and persists the result and replay history.

- Browser. Set `DATASET_DOCTOR_RESEARCH_WEB=1`, bind the local server to loopback, and open `/research/`.
- CLI. Run `python -m doctor research --help`.
- SDK. Import `ResearchStore` and `ResearchConfig` from `doctor.research`.

Keep the SQLite file, experiment token, and exported results private. Research Mode is scoped to a local deployment and supported tabular tasks. See the [architecture](docs/research/RESEARCH_MODE_ARCHITECTURE.md), [validation results](docs/research/UPDATED_TEST_RESULTS.json), and [release limitations](docs/research/RELEASE_READINESS.md).

### Experimental treatment selection

Research Mode also supports `--selector guarded`, which retains a simpler reference policy when paired development-fold gains are small or inconsistent. The highest-mean selector remains the default. The [effectiveness report](docs/effectiveness/TREATMENT_SELECTION_ANALYSIS.md) documents the development results and their limits.
