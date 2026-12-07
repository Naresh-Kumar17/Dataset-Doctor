# Research mode progress

- Baseline commit 3b48ce1e868455fc147557137959ca83e43d129a. Source and preserved independent regression verification started before changes.
- Architecture decision. Keep the established web workflow exploratory. Route research operations through a shared service with a durable SQLite lifecycle and explicit evidence boundaries.
- Selected scope. Tabular classification and regression. Predefined offline candidate search, one outer holdout, grouped or chronological split configuration where feasible, and no provider-dependent model selection.

- The starting baseline produced 361 permanent passes plus 26 of the 27 preserved independent assertions. The original joint XOR expectation remains the single independent failure.
- The local CLI lifecycle completed including replay. Chrome verified creation, development analysis, freeze, final evaluation, recovery of the cached result after refresh, and manifest download.
- All seven targeted mutations were detected. Fresh pinned Windows replay reproduced all three split fixtures. Linux execution was unavailable.
- The benchmark recorded 16 offline comparisons with identical results on same-environment repeat. A dependency advisory scan found no matches among the 49 queried pins.
- No push, deployment or release was performed.
- Final full regression suite passed 373 cases with zero failures and zero skips. Coverage measured 72.70% of statements and 67.09% of branches. The 82-case focused suite also passed.
