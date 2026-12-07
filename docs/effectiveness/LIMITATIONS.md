# Limitations

- Four development families and two reused split seeds do not support uncertainty estimates about efficacy. Synthetic corruption mechanisms and provisional practical thresholds need validation on realistic workflows and independent cohorts.
- Some baseline treatments are effectively duplicates on numeric cases. The linear implementation requires imputation, so it has no native arm. The bounded Doctor policy covers missingness only, with no paid or remote AI, no full advisor ablation, and no unverified novelty claim.
- Provenance flags depend on declarations. Joint association screens can identify predictive relationships without identifying availability, and a false declaration can still mislead the system.
- Artifact replay remains a Windows result. Development grid timings are shared implementation timings. Whole-process memory and separate per-arm time were not measured in this phase.
- Interrupting the process after scoring but before commit left no published result. A fresh process successfully reevaluated the frozen experiment. The aborted attempt did not appear in the audit trail. Persistent crash-attempt logging is still unresolved.
- Research Mode remains local-only. Account-bound isolation, public deployment and confirmatory efficacy remain open.

A manual GitHub Actions workflow defines Windows capture and Linux replay using pinned versions. The workflow file parsed locally. It has not run, and no Linux parity is claimed.
