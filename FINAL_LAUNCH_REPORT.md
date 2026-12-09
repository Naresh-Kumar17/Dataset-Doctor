# Dataset Doctor final launch report

## Verdict

**GO WITH LIMITATIONS** for the open-source prototype announcement. The owner authorized MIT for code he owns and has the right to license, and the repository now includes the [MIT License](LICENSE). The release check identified no redistribution conflict in the materials reviewed. Research and deployment retain the local prototype scope described below.

## Changes and findings

| File | Change |
| --- | --- |
| `README.md` | Replaced unsupported performance and production claims, stale hosted-demo and preview references, and placeholder examples with local installation, a bundled example, workflows, architecture, evidence, limitations, and contribution instructions. |
| `LICENSE`, `docs/assets/license-mit.svg` | Added the standard MIT text with © 2026 Naresh Kumar and a local README badge linked to it. |
| `app/static/favicon.svg`, `app/templates/base.html`, `app/templates/research.html` | Added a favicon based on the stethoscope symbol used in the project's branding and linked it from both workspaces. |
| `app/templates/index.html` | Made the native CSV picker keyboard-reachable, exposed upload errors as alerts, allowed the sample grid to fit narrow screens, and corrected sample descriptions. |
| `app/static/style.css` | Added a visible focus outline and let the four dashboard steps wrap at mobile widths. |
| `app/templates/module.html` | Replaced the leakage screen's guarantee with guidance on reviewing feature availability. |
| `FINAL_LAUNCH_REPORT.md` | Recorded release checks, limitations, and demo steps. |

## Licensing and attribution

- The source and fixture history reviewed lists Naresh-Kumar17. The tree review found no vendored third-party packages or separately licensed code files. Package dependencies are installed independently and retain their upstream licenses. Space Grotesk and JetBrains Mono are fetched from Google Fonts and retain their SIL Open Font Licenses. [Space Grotesk license files](https://github.com/google/fonts/tree/main/ofl/spacegrotesk) · [JetBrains Mono license](https://github.com/JetBrains/JetBrainsMono/blob/master/OFL.txt)
- The bundled CSV inputs are project-generated synthetic fixtures. The planted samples have an in-repository generator. The accident sample has a separate synthetic generator, and both copies of Patient Zero are byte-identical and were introduced together as generated stress data. [Planted fixture generator](tools/make_planted.py) · [Accident sample generator](tools/make_accident_sample.py)
- Research scripts load upstream examples through the installed scikit-learn package. The tracked evidence preserves benchmark outputs, metadata, and attribution. The upstream source tables are absent from the tracked inputs. The development Wine experiment masked alcohol values in memory. Wine is credited to Stefan Aeberhard and M. Forina (1992), UCI Machine Learning Repository, under CC BY 4.0. The dataset registry records unverified redistribution terms for the upstream diabetes source and confirms that its source rows are absent. [UCI Wine source and attribution](https://archive.ics.uci.edu/dataset/109/wine) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Development data registry](docs/effectiveness/DATASET_REGISTRY.csv)

## Scientific evidence and frozen configuration

- The initial Git tree was clean on `main` at `f8bddad`. No core Python code, fixtures, tests, audit artifacts, or frozen research files changed. The frozen JSON checksum matches the published SHA-256 `bd7d75ca32669d74d5f6be01f3797bd547b26cf3e38fe55aebedc2e9aa78b279`.
- The archived freeze results record 379 permanent passes and 26 of 27 preserved independent passes. The two critical repairs cover stress-simulator label fitting and SDK attribution preprocessing. The development archive records 182 comparisons and 25 of 28 matching selector outcomes. The frozen protocol records zero confirmatory experiments. [Test evidence](docs/freeze/UPDATED_TEST_RESULTS.json) · [Repair evidence](docs/remediation/FIX_IMPLEMENTATION_REPORT.md) · [Development results](docs/freeze/FINAL_DEVELOPMENT_REPORT.md)
- Counted 182 rows in the archived development comparison CSV and independently paired the baseline and guarded records by dataset, issue family, seed, and estimator. Scores matched in 25 of 28 pairs.

## Repository hygiene

- The tracked-tree credential pattern scan found no provider key, GitHub token, or private-key matches. The local `.env`, research database directory, upload cache, and Python caches are ignored. No tracked local database or log was found. The preserved remediation JSON retains the historical failure details with the private local path redacted. The largest tracked file is the 3.7 MB development evidence archive.

## Final release checks

- Verified 14 repository-relative README link targets, including the license badge, the license file, and the attribution section anchor. Confirmed the GitHub project destination and received HTTP 200 from both exact localhost links with Research Mode enabled.
- Both workspaces advertised the favicon, and the static endpoint served it as `image/svg+xml` with HTTP 200. The final Git diff passed its whitespace check, and the frozen configuration SHA-256 matched the published checksum.
- The test results and benchmark evidence below were carried forward from the pre-launch inspection.

## Browser workflows

- Chrome at 390 px completed CSV upload, target lock, quality assessment, bulk treatment, model comparison, core manifest download, and execution of the downloaded cleaning script to produce `cleaned_data.csv`.
- Chrome completed the Research Mode lifecycle on the synthetic fixture from the existing test suite, including creation, development exploration, freeze, holdout scoring, recovery after reload, and manifest download. The clean-control fixture exceeded the 64-level categorical cap and received a readable validation error at freeze. No confirmatory dataset was accessed.
- At 320, 390, and 1440 px, the landing page and quality dashboard fit the viewport with outbound requests blocked. Tab and Space opened the native chooser, an invalid file produced a readable error, and the Customer Churn sample showed its planted leakage. The checked pages emitted no uncaught JavaScript errors. The app uses a single light theme.
- With the upload response delayed, the progress card appeared before the validation error. The individual leakage action accepted confirmation, and the subsequent pipeline screen exposed its core experiment export control.

## Installation and functional smoke tests

- Installed the Windows constraints in a fresh Python 3.14.7 environment. `pip check`, loopback Uvicorn startup, and the README's CLI audit example passed. The pinned environment also passed the Chrome exploratory workflow and cleaning-script execution.
- **379 permanent tests passed** in 213.42 seconds with one Starlette TestClient deprecation warning. The independent assertions above are archived results.
- Verified the README's UTF-8 consultation command with AI provider credentials disabled. It printed the offline report and wrote a Markdown copy.
- **97 targeted tests passed** across web routes, user workflows, Research Mode, manifests, loading, and offline consultation. These exercised regression, classification, missing values, duplicates, categorical features, suspected leakage, and export replay.
- Empty CSV, a ragged CSV row, and a binary spreadsheet payload each returned HTTP 400 with explanatory messages in separate upload requests.

## Remaining issues

| Priority | Issue |
| --- | --- |
| P1 | Research and deployment scope remains local. Linux replay was not executed in the recorded validation. |
| P1 | Redirecting CLI consultation output under Windows CP1252 can fail on report characters. The README documents `python -X utf8`. The frozen implementation pins `doctor/cli.py`. |
| P2 | The pinned Starlette TestClient emits a deprecation warning. |
| P2 | The scanner can miss joint-only XOR proxies. Treatment effectiveness and scientific superiority remain unverified, and the frozen confirmatory protocol has zero recorded runs. |

## Suggested 30–45 second demo

1. Open the local landing page and choose **Load Leakage Dataset** under **Customer Churn**. The bundled synthetic fixture `data/planted/leakage.csv` opens with `target` already locked.
2. Select **Run Full Dataset Health Check**, then **Data Leakage Hunter**. Pause on the flagged `target_copy` and its evidence.
3. On the `target_copy` row, select **Drop Leaking Column**, then **Apply Leakage Fix**. Open **Treatment Plan** and show **Export Core Experiment** or the cleaning-script export.
4. Describe the flagged association and the export. Use the model matrix only if there is time to explain the split and metrics. Avoid promises about improvement on new data.

## Startup

Run from the repository root with Windows PowerShell and Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints-windows-py314.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [Exploratory Mode](http://127.0.0.1:8000/). For a separate local Research Mode run, set the environment variable before starting the loopback server.

```powershell
$env:DATASET_DOCTOR_RESEARCH_WEB = '1'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [Research Mode](http://127.0.0.1:8000/research/). The default SQLite location is `experiments/research.sqlite3`.
