# Offline benchmark pilot

Four dataset cases used one shared outer split per case and identical depth search budgets. The cases were a clean synthetic problem, its corrupted version, and masked versions of the scikit-learn breast cancer and diabetes datasets. The four arms were native RandomForest handling, a conventional median imputer, a per-column median rule, and the bounded Dataset Doctor missingness detector/advisor policy. This last arm is a selected offline workflow, with the same policy used in Research Mode. It does not cover every legacy advisor or model.

| Dataset and metric | Native | Conventional | Rule | Dataset Doctor |
| --- | ---: | ---: | ---: | ---: |
| Synthetic clean, balanced accuracy | .8864 | .8864 | .8864 | .8864 |
| Synthetic corrupted, balanced accuracy | .7955 | .7500 | .7500 | .7273 |
| Breast cancer, balanced accuracy | .9792 | .9931 | .9931 | .9931 |
| Diabetes, MAE | 51.263 | 48.812 | 48.812 | 48.777 |

The three non-native arms each performed worse than native on one of four cases. Dataset Doctor and the explicit rule abstained on one clean case each. The narrow NaN-column screen found all three planted columns, with zero false positives in these cases. These are column counts, not estimates of diagnostic performance across defect types. Treatment selection used only the inner scores. The CSV records the gap to the best inner arm as descriptive selection evidence.

The benchmark uses one seed and reuses a synthetic family across two cases. It supports neither uncertainty intervals nor claims of superiority. The CSV includes selection runtime and peak Python traced allocations, rather than whole-process RSS. All cases were rerun against the same frozen configuration and exact equality checks are recorded per row. The bounded pilot deliberately reused outer rows to compare predetermined arms and is separate from the single-result interactive lifecycle. No provider or human arms were run.
