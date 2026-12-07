# Security and deployment scope

Research Mode is disabled by default and limited to an explicitly enabled loopback deployment. Do not enable it behind an Internet-accessible reverse proxy. Persistent SQLite files must live in a private directory. The application uses per-experiment random capabilities, stores their digests, avoids putting capabilities in URLs, and marks research responses `Cache-Control: no-store`. This is a single-user/local ownership model rather than public multi-tenant authentication.

Bounded controls include a 12 MiB web upload limit (or a stricter configured loader limit), bounded row and column counts, bounded category expansion, a fixed candidate grid and single-threaded model fits. SQLite serializes scoring. The app stores no original CSV file in its research DB. The score artifact can contain sensitive predictions and feature names. Restrict database and export access at the filesystem level.

The tests cover disabled and non-loopback access, missing/wrong capabilities, uploads, cross-mode invalidation and concurrent scoring. The 49 pinned Windows packages were queried with pip-audit's advisory service and no matches were reported at the time of the run. That scan was limited to listed pins and does not certify the deployed host, all installations, or future advisories. No active exploitation, production probing, or paid provider calls were used.

Public hosting remains outside scope. Shared-host authentication, durable crash recovery, retention and deletion policy, fair per-user scheduling and independent deployment validation are unresolved release requirements.
