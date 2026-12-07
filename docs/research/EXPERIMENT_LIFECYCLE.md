# Experiment lifecycle

| State | Meaning and allowed transition |
| --- | --- |
| CREATED | Recorded as the first event in the creation transaction. Valid split construction immediately proceeds to PARTITIONED. |
| PARTITIONED | Original input fingerprint, explicit configuration and partition identities are stored. Explore, freeze, or invalidate. |
| EXPLORING | Development-only diagnosis occurred. Repeat development diagnosis, freeze, or invalidate. |
| CONFIGURATION_FROZEN | Inner selection and row evidence are stored. Evaluate or invalidate. Configuration is immutable from creation and cannot be edited in place. |
| FINAL_EVALUATED | Final score and predictions are persisted. Evaluate returns the recorded result. Export and invalidate are available. |
| INVALIDATED | Confirmatory operations and release export are disallowed. Use a fresh dataset for another eligible run. |

The exact same normalized fingerprint is marked exposed globally within one database after final scoring, declared access or a cooperating legacy web upload. Other records become ineligible. The service stores hashed random capabilities rather than access tokens. It verifies a capability for every experiment operation. SQLite serializes state changes and atomically commits final score, exposure and events. A caught fit/scoring failure consumes the holdout conservatively. A process crash before publication can roll back the transaction. Startup recovery and durable in-flight attempt tracking are future work.

**Methodology freeze update.** Final scoring now commits an attempt ID and consumes eligibility in a transaction before scoring. A crash leaves a visible unfinished attempt and blocks re-scoring. Explicit invalidation closes a stopped attempt with a persistent aborted event. See the [final development report](../freeze/FINAL_DEVELOPMENT_REPORT.md).
