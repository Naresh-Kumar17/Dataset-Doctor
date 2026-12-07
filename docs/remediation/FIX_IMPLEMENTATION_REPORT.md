# Fix implementation

| Finding | Original behavior and cause | Change and regression |
| --- | --- | --- |
| CV04 | Stress simulator concatenated held-out and training labels during fitting | Training-only label vocabulary with explicit rejection of unseen targets. The original fit spy remains a regression. |
| CV05 | SDK attribution transformed the entire development set with its prefit pipeline | SDK passes raw development rows and decisions to the explainer. CV05 instruments actual imputer fit row IDs. The existing web tests observe attribution fit and validation partitions. |
| LEAK03 | Scanner skipped a feature named id before equality testing | Structural equality runs first. Parameterized coverage across seven names, numeric, Boolean and categorical labels, with a randomized identifier as a negative control. |
| LEAK02 | The univariate scanner missed a deterministic XOR relationship | Scientific scope decision recorded in the boundaries report. The original executable assertion remains in the audit package, and the in-repo characterization proves the planted XOR before checking the scanner's observed behavior. |
| EXP01 | The partitioned standalone interface cleaned the entire file into one output | Configured partition outputs are both written. Fitted standalone replay requires an original manifest. A separate, versioned core experiment export reproduces transformations, predictions, and metrics through the installed application. |
| ING04 | pandas interpreted extra fields as an implicit index | Quote-aware record width validation, explicit duplicate/missing header failures, preserved byte budget, and regression tests for quoting, escapes, multiline fields and delimiters. |
| API01 | API route called object methods on arbitrary JSON | Typed consultation and stress requests return validation errors. Provider responses require structured fields and known feature names. External payloads omit diagnostic narratives and slice values. |

The full original suite is retained. See [regression results](REGRESSION_TEST_RESULTS.json), [evaluation boundaries](EVALUATION_BOUNDARY_REPORT.md) and [export limitations](EXPORT_VALIDATION_REPORT.md).

Coverage and mutation numbers describe the executed scope. Four targeted mutations of stress label fitting, attribution refitting, identifier checks and CSV width validation were all caught. This is a deliberately small set. A broad mutation campaign remains open.
