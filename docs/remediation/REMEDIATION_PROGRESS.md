# Remediation progress

- Starting commit a6dde8e8485f477783f448a9d69b8513e8486bce. Local remediation branch codex/post-audit-remediation.
- Original audit reports and code reviewed. Fresh baseline reproduced 20 passes and the same seven failures. Both revisions referred to the same commit at branch creation.
- Implemented the CV04 and CV05 fixes first. Parser, API contracts, provenance, structured advisor folds, evaluation history and replay followed.
- See the implementation, boundaries, export and release reports for evidence and remaining work.

## Verification commands

Install optional test tooling with `python -m pip install -r requirements-dev.txt`. Run `python -m coverage run --branch --source=doctor,app -m pytest` followed by `python -m coverage report`. Use `python -m tools.audit_mutations` for the four targeted changes to fit, scan, and parsing behavior. The browser runner requires the Node Playwright module and Chrome. Set `AUDIT_PLAYWRIGHT` to the module path and `AUDIT_PYTHON` to the interpreter path, then run `node tools/audit_remediation_browser.cjs` from the repository root.

## Recorded result

The final isolated checkout matched the working tree for 119 source and test files after newline normalization. The permanent suite passed 361 cases with zero failures, skips or blocks, including the Hypothesis properties. Statement coverage was 72.0% and branch coverage was 67.2% across the measured application and library files. The untouched audit suite passed 26 of its 27 assertions after remediation. The remaining assertion is the original XOR detection requirement, which the permanent suite preserves as a scope characterization. Four targeted mutations were caught, Chrome passed both export controls, and the matched benchmark scores and row counts were identical.
