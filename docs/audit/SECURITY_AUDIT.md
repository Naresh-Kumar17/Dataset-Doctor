# Defensive security review

The web app intentionally admits anonymous visitors. Legacy login and logout routes redirect. Dataset sessions use UUIDs and expire after an hour of inactivity. The process keeps session data in memory. Account authentication and account-bound dataset ownership should not be inferred from those controls. Cross-user isolation under deployment conditions remains unverified.

The loader now caps file and stream reads before parsing. The HTTP route already counted chunks; the defect also affected SDK and local file callers. AI consultations default to offline across the SDK, CLI, HTTP and MCP. Explicit external-provider selections can send column names, diagnostic findings and subgroup descriptions to the provider. Provider failures omit exception details from warnings. The Gemini key travels in a request header. Exported script paths use Python string literals to preserve quoting.

Bandit scanned app and doctor. It reported 15 low and 5 medium findings, with zero high severity findings. The medium results were URL opening in doctor/ai_consultant.py (217 and 259) and generated-code execution in doctor/bench.py (503, 845, 1106). The benchmark code runs locally against fixtures. Review provenance before executing any generated artifact. pip-audit reported no known vulnerabilities for its resolution of requirements.txt.

Open risks include external narrative accuracy, privacy of diagnostic metadata, untrusted text in AI prompts, spreadsheet formula handling, MCP filesystem boundaries, browser CSRF protections and concurrent session access. Static scan results do not establish isolation or resolve these risks.

An additional advisory scan of the exact Windows constraints found 44 advisories across three packages. The audit updated Pillow 12.3.0 to 13.0.0, Werkzeug 3.1.8 to 3.1.9 and opentelemetry-api 1.45.1 to 1.45.2. The pinned rescan reported no known vulnerabilities. Reproduce with python -m pip_audit -r constraints-windows-py314.txt --no-deps --disable-pip. The clean environment passed pip check after installing those pins.

A four-client concurrency check verified that each normal upload returned only its own synthetic marker. This covers ordinary independent sessions in one process. It does not validate stolen-token handling or multi-worker routing.
