# Boundary instrumentation

`tests/test_research.py` wraps actual `ColumnTransformer.fit_transform` and `NullDetector.detect` methods. It compares the observed fit and diagnosis row IDs with the inner fold records and rejects test-only values, missingness and categories at fit time. Development selection remains identical under a poisoned outer dataset with fixed partitions. The final fitted-state SHA-256 stays equal across clean and poisoned held-out sets. The model can predict on unseen feature categories and rejects an unseen target class.

Structured tests validate group disjointness and chronological ordering for inner and outer partitions, with a separate generative suite for split sizes and independent seeds. Additional tests exercise duplicate rejection, future provenance, capability checks, concurrent evaluation and restart. Research manifests record the actual row IDs supplied to feature-type inference, diagnosis, remediation and preprocessing/estimator stages. Tests preserve the previous CV04/CV05 fit instrumentation in the permanent suite.

Research Mode has no provider, explainability, or stress simulator side channel. Their legacy paths have different contracts and are outside the research boundary. The current mutation run targets validation-row fitting, cached final scoring, duplicate rejection, and four earlier audit invariants.
