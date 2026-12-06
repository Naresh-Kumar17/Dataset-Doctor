# Release decision

**CONDITIONALLY READY for local testing with non-sensitive datasets.** The random-row evaluation workflow, bounded loader, offline consultation and report changes have regression coverage. The application deliberately exposes anonymous routes. Shared hosting for sensitive data requires a separate ownership and isolation decision.

Before a public beta:

1. Exercise group- and time-dependent workflows end to end. Verify all model selection and interactive cleaning decisions against an untouched final evaluation partition.
2. Validate the web session boundary in the intended deployment, including cross-session access, CSRF, lifecycle and concurrent requests. Review MCP file access and externally generated narratives.
3. Measure subgroup uncertainty and validate exported transformations across supported schemas and environments. Use separate public datasets for detection accuracy and strategy comparisons.
4. Triage lint, type and scanner findings. Expand tests around weakly covered paths. CI runs the Windows pinned environment; hosted CI execution requires a repository event.

The coverage target, exhaustive statistical validation and multi-platform reproducibility remain open. No production deployment or push is part of this audit.

## Publishing scope

A public source repository and a hosted service are separate release decisions. Publish the source as a preview for local use after reviewing the staged files for credentials, private datasets, and generated artifacts. The hosted application currently uses anonymous, in-memory sessions. A shared deployment accepting sensitive uploads still requires authenticated ownership, an explicit retention policy, and isolation tests in the actual hosting configuration.
Release packaging also needs the LICENSE file referenced by the README. Confirm the copyright holder and terms before adding the license. Publish only datasets that can be redistributed under their applicable terms.

## Next engineering work

1. Connect the web benchmark to fold-fitted remediation using the original dataset and recorded decision specifications. Compare with an unremediated baseline on identical splits.
2. Add account-bound dataset ownership and verify read, update and delete boundaries against the intended multi-worker deployment.
3. Report subgroup denominators and uncertainty, with explicit behavior for small groups, and add coverage around the resulting decision paths.
