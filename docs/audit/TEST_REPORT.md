# Test evidence

Baseline on the existing working tree, CPython 3.14 on Windows, python -m pytest -q --tb=line: 247 passed in 146.35 seconds. Baseline coverage was not collected.

## Additional checks

- python -m doctor.bench --all — 19 gates passed in a temporary source copy.
- python -m tools.audit_benchmark — completed all five sizes and three real datasets. See BENCHMARK_REPORT.md.
- python -m ruff check --no-cache --statistics app doctor tests tools — 1,178 findings at scan time.
- python -m ruff format --check --no-cache app doctor tests tools — 99 files would change, six already formatted. Broad formatting changes were deferred.
- python -m mypy --ignore-missing-imports doctor/loader.py — followed imports and reported 65 errors across 17 files. Includes incompatible fixer method overrides and unchecked optional values.
- python -m bandit -r app doctor — 15 low, five medium. python -m pip_audit -r requirements.txt — no known vulnerabilities in the resolved requirements.
- git diff --check — passed with Git line-ending conversion notices.
- An intermediate sandboxed suite had 234 passed, nine failed and eight setup errors, including access denied to pytest temporary paths. A normal-permissions run had 252 passed and one stale test expecting the old production-survival heading. The UI test now checks the replacement diagnostic-risk heading. A coverage run collected before that test edit finished with 255 passed and the same one failure.

The headless Chrome workflow passed via python -m tools.audit_browser using Playwright, the bundled accident sample and a loopback server. It covered real file upload, target selection and diagnostic report display. The broader cleaning, export, CLI and MCP integration workflows ran through pytest.

A clean Windows x64 CPython 3.14 environment installed from requirements.txt with constraints-windows-py314.txt. pip check reported no broken requirements. At that point 257 tests passed in 140.98 seconds with one Starlette TestClient deprecation warning. A separate complete coverage run passed the same 257 cases in 181.29 seconds with 70% statement coverage across app and doctor.

An intermediate post-guard run produced 258 passes and one failure. The existing tiny-dataset workflow intentionally removes the target with an explicit user decision. The implementation now preserves that override and protects the target on automated leakage decisions. The original assertion was retained.

## Final pinned verification

CPython 3.14 in the patched Windows environment passed 260 cases in 166.16 seconds using python -m pytest -q --tb=line. The coverage run passed all 260 in 144.04 seconds and reported 70% statement coverage for app and doctor. Both runs had zero failed and zero skipped cases and one Starlette TestClient deprecation warning. The final count adds 13 cases to the 247-case baseline. Baseline coverage remains unmeasured.

Reproduce coverage by installing coverage and running python -m coverage run --source=doctor,app -m pytest -q, followed by python -m coverage report. The exact patched pins passed pip check and pip-audit.
Final serial benchmark rerun passed all 19 gates. See BENCHMARK_REPORT.md for the timing-sensitive intermediate result.
Structured holdout and SDK validation follow-up: 264 tests passed in 105.10 seconds using python -m pytest -q --tb=line -p no:cacheprovider in the pinned Windows environment, with the existing Starlette TestClient warning. Coverage was not remeasured for this follow-up.
Web and MCP structured evaluation follow-up: all 267 tests passed in 207.01 seconds in the pinned Windows environment, with the existing Starlette TestClient warning. The added HTTP cases exercise grouped and chronological upload-to-evaluation flows.
Structured multi-model web follow-up: 267 tests passed in 155.59 seconds in the pinned Windows environment. The existing grouped and chronological HTTP cases now also check each multi-model report. The Starlette TestClient warning persisted.
Structured diagnostic follow-up: 267 tests passed in 159.09 seconds. The grouped and chronological HTTP workflows now verify that both Error Analysis and Explainability produce results. The existing Starlette TestClient warning persisted.
Fold-specific remediation follow-up: 268 tests passed in 126.75 seconds in the pinned Windows environment. The added regression verifies five distinct fold-fit row sets and a separate final fit, with no held-out rows entering any fit. The existing Starlette TestClient warning persisted.
Evaluation input validation follow-up: 270 tests passed in 118.45 seconds in the pinned Windows environment. The two added regressions cover unseen held-out classes and unsupported task types. The existing Starlette TestClient warning persisted.
