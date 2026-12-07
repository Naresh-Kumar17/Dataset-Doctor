# Holdout protection

Source is `doctor/research.py`. Final scoring requires a frozen record, matching dataset fingerprint and runtime, and an unexposed holdout. In-memory browser state can be recreated from the experiment ID and its private capability. The dataset itself is supplied again and checked before work.

`test_persistent_lifecycle_concurrent_export_and_replay` verifies two concurrent callers receive equal results, with one final scoring event, across recreated store instances. It also verifies that a second experiment against the same fingerprint becomes ineligible. Separate cases cover explicit invalidation, web cross-mode exposure, mismatched capabilities and invalidation after an unseen holdout class. The browser runner checks that reloading and providing the capability returns the same recorded final result.

An application cannot see whether a user reads their original CSV, uses another SQLite store, changes row order, or reconstructs a near copy. Fingerprints identify a particular normalized table and ordering. Call invalidate if eligibility is compromised externally. Research Mode is local and does not provide a security boundary against the machine operator or a user who controls the original file.
