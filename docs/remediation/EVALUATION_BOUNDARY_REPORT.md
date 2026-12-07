# Evaluation boundaries

| Path | Boundary and evidence |
| --- | --- |
| Core evaluator | CV01 uses a poisoned outer feature and records actual preprocessing fit rows. The existing evaluator fits fixed decisions and preprocessing inside fold partitions. Custom decisions formed earlier still carry the selection history. |
| Stress | CV04 observes the label encoder on the adverse label fixture. The vocabulary and preprocessor use training values. Novel test labels cause an explicit error. |
| SDK and web attribution | Raw outer training frame and unfitted decisions enter the explainer. It chooses its internal validation split before replay and fitting. SDK CV05 observes the remediation fit directly. |
| Multi-model | The selected model family comes from inner training-side evaluation in the existing implementation. The web still displays outer scores for multiple candidates and allows repeated evaluation. |
| Advisors | Null, outlier and imbalance advisor measurement share the structured fold constructor. Group IDs are disjoint and timestamps strictly ordered in the regression. The measured null-advice endpoint uses original development rows. SDK structured auto-remediation uses rules for its outlier selection when earlier treatments may have altered structure metadata. |
| SDK adaptive access | Exploratory requests split development rows again. An explicit final request requires an unused outer holdout and closes its evaluation path for that instance. In-memory events record purpose, outer access and decision identities. |
| Web adaptive access | Major evaluation paths record session-local purpose and outer access. Dashboards and preview/cleaning routes are exploratory and may expose information from all rows. The event list is bounded, volatile and user-session scoped. |
| Remote consultation | Explicit supervised consultation uses development-side input. Only schema, counts and aggregate status flow into the remote prompt. Provider prose remains advisory. |

**Joint leakage scope.** A deterministic XOR can describe both an admissible pre-event predictor and a post-event proxy. The observed joint distributions are the same. A brute-force interaction search would scale with feature-pair count and burden high-dimensional inputs with candidate false alarms. This branch retains the XOR fixture and supports explicit `FeatureProvenance` in the detector context, including availability, collection timestamp, entity role and outcome/after-event declarations. Collection timestamps are descriptive until an application supplies a prediction-time contract. There is no generic multivariate confirmation rule.

**Open release work.** Bulk web treatment selection and display still use full-data diagnostics in places. Advisor selection is not re-run inside every higher-level evaluation fold. Neither in-memory SDK history nor session history controls inspection of exposed DataFrames, usage across objects, or future deployments. Dedicated confirmatory web partitions, durable experiment events and broader instrumentation across MCP, CLI and treatment permutations remain necessary.

The additional structured null-advisor regression intercepts preprocessor fits, compares actual row sets against the selected group or chronological folds, and checks that the split metadata is excluded from model features. The selected test script covers both structured modes.

The compatibility SDK evaluation mode can repeatedly score the outer partition until an explicit final evaluation closes it. The export call also scores that partition and consumes its eligibility for a subsequent final request. The current final SDK call returns metrics only. Capturing a replay artifact from a single final call without re-scoring is separate follow-up work.
