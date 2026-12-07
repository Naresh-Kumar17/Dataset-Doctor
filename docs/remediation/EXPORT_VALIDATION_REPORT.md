# Export validation

| Mode | Interface | Scope |
| --- | --- | --- |
| Cleaning | Web `/decide/export` and SDK `export_script` | Replays supported fitted cleaning steps into a CSV. The Chrome workflow executed the generated cleaner. |
| Partitioned cleaning | `export_standalone_script` | Emits separate train/test files. Manifest-backed replay uses recorded positions and checks the input fingerprint. A fitted pipeline requires its original manifest. |
| Core experiment | SDK `export_experiment` and web `POST /api/experiment/export` | Records a fixed RandomForest evaluation of the current decisions. Stores input fingerprint, positions, split/configuration, dependencies, CV and holdout metrics, test predictions and remediated-data hashes. |

Replay with `python -m doctor.export experiment.json dataset.csv output`. It rejects version drift, invalid/overlapping positions, dataset fingerprint mismatches and any discrepancy in recorded outputs. EXP01 executes the standalone output in isolated Python mode. EXP02 verifies exact median transformation parity. The versioned experiment regression runs replay in a separate process and checks predictions and metrics through the recorded outcome plus test row alignment and unchanged labels. The subprocess used the same dependency installation. Model-kind expansion, independently provisioned environments and cross-platform parity remain unverified.

The JSON contains holdout predictions. Handle it as an experiment artifact that may contain sensitive labels or decision parameters. SDK frames with custom indices or parsing semantics need a matching original loader contract. The command-line replay supports the normal CSV loader. Its deterministic checks do not establish parity for arbitrary third-party estimators, the multi-model table, PDF reports, or browser session state.

Compatibility regression during implementation: the first partitioned exporter changed a custom single-output call. The unchanged manifest test caught the extra file. Custom output with no manifest and no test path now retains legacy single-file behavior. The default names produce the partitioned outputs. The `partitioned` keyword lets callers select the intended mode explicitly.

The updated Chrome workflow checks both export modes. It renders the multi-model table, uses the core experiment download control, checks the JSON format and held-out prediction count, and executes the separate cleaning export.

The original public single-output cleaning signature is covered by the unchanged manifest suite. Use an explicit partitioned export or the experiment JSON when test-row provenance is required. The core export currently performs an evaluation when requested. It does not archive the output of a previously closed SDK final evaluation.
