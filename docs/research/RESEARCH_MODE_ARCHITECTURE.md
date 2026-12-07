# Research Mode architecture

The local browser workspace at `/research/`, the `doctor research` CLI, and the Python `ResearchStore` SDK use the same durable service. The existing web workflow is Exploratory Mode. Its dataset profiles and metrics are suitable for investigation.

| Layer | Implementation |
| --- | --- |
| Input and partition control | `doctor/research_evaluation.py` validates supported tabular tasks, enforces resource bounds and uses the existing split implementation. |
| Model and treatment selection | The shared evaluator runs the Cartesian product of a declared treatment policy set and two forest depths on training-side folds. |
| Lifecycle and replay | `doctor/research.py` stores ownership, transitions, split positions, fit traces and final evidence in SQLite. |
| Interfaces | `app/routes/research.py`, `app/templates/research.html`, and `doctor/research_cli.py` call the same service. |
| Exploration bridge | With Research Mode enabled, legacy web uploads and bundled sample loads register same-store full-dataset exposure before publishing the profile. |

The API requires opt-in and loopback. Bind the server to loopback and set `DATASET_DOCTOR_RESEARCH_WEB=1`. `DATASET_DOCTOR_RESEARCH_DB` can point to a private persistent path. SDK clients import `ResearchStore` and `ResearchConfig` and call create, explore, freeze, evaluate and export. CLI clients run `python -m doctor research --help`. After creation set `DATASET_DOCTOR_EXPERIMENT_TOKEN` privately for later CLI calls.

Research Mode scopes its estimator, diagnosis and treatments explicitly. Legacy stress simulation, attribution, AI consultation, MCP and multi-model reporting remain exploratory. Where research-compatible variants do not yet exist, the Research Mode interfaces provide no route to run them against the holdout.
