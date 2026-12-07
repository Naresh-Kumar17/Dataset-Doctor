# Execution budget

The matched six-block development timing averaged 3.198 seconds for a full guard search and 0.663 seconds for estimator-aware selection, before final fitting. Scaling these timings directly is unreliable. Datasets can reach 1,000 rows and 25 columns and grouped/time validation may yield fewer folds.

At most two seed repetitions and 24 independent families permit up to 2,592 fits, including 50 forest candidates/folds and four final arm fits per seed and family. Use one model thread and a 4 CPU-hour, 2 GiB RSS, 400 MiB result-artifact cap. These are operator limits, not measured maxima. Pilot with a synthetic file near the cap in the intended environment before authorized confirmatory execution. The runner limits dimensions, family count and upload bytes and relies on the operator to terminate at machine limits. Each attempt is flushed to disk so a stopped study is visibly incomplete.

A capacity cap does not determine a sufficient dataset count. Finish independent precision planning before selecting the registry size.
