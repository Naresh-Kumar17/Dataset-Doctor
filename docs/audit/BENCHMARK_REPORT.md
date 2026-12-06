# Benchmark evidence

Run python -m tools.audit_benchmark. This uses installed scikit-learn datasets, seed 42 and the fast evaluator. Each pair uses the same test records. The second training set has missing values in the first feature on every fifth row. These are sensitivity measurements across one split. No treatment was selected using the test scores.

|Dataset and held-out metric|Original training|Corrupted training|
|---|---:|---:|
|Iris, accuracy|0.9000|0.9333|
|Wine, accuracy|1.0000|0.9722|
|Diabetes, RMSE|55.1743|55.7322|
|Diabetes, MAE|44.7654|45.0791|

On an 8,000,000-byte BytesIO positioned at offset 1 with a 100,000-byte limit, the original loader consumed 7,999,999 bytes. Peak traced allocations were 8,001,014 bytes, elapsed 0.006965 s. After the fix it consumed 100,001 bytes, peaked at 101,111 bytes and took 0.000177 s. The input allocation preceded tracing. These are single-process observations, not total process memory measurements.

|Two-column CSV rows|Elapsed seconds|
|---:|---:|
|100|0.01689|
|1,000|0.00538|
|10,000|0.00681|
|100,000|0.06577|
|1,000,000|0.73815|

The existing python -m doctor.bench --all suite reported 19 passing gates on a temporary source and fixture copy. The runner writes bench_results.json. The original working-tree benchmark artifact was preserved. Concurrent HTTP latency and production workload measurements remain open.

A second run included 100-row inputs with 10, 100 and 1,000 columns. Parse times were 0.00451, 0.00938 and 0.06310 seconds respectively. The three real-dataset metric pairs reproduced to the displayed precision.

For injected NaNs, count a column as positive when the null detector reports a nonzero nan_count. Across Iris, Wine and Diabetes the column-level totals were TP=3, FP=0, FN=0, TN=27. Precision and recall were 1.0, and the false-positive rate was 0/27. These denominators apply only to native NaNs injected into one column per training dataset. The separate planted null gate matched expected aggregate counts for 850 planted values and reported zero certain findings on its clean control.

Four concurrent FastAPI TestClient sessions each uploaded a distinct two-column CSV of 100 rows and followed the redirect to its profile. All four returned the correct private marker and omitted the markers of the other sessions. Observed end-to-end times were 0.438, 0.436, 0.396 and 0.437 seconds. This measures in-process requests, with no network or reverse proxy in the path.

After moving model-family selection into training validation, the final serial run passed all 19 gates on the patched pins. The multi-model gate completed in 0.945 seconds against its 4.0-second budget. An earlier concurrent run took 4.600 seconds for that gate and passed 18 of 19, so the latency requirement remains workload-sensitive.
