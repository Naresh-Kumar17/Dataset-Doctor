# Abstention and the inexpensive baseline

Each estimator-aware row reuses the existing matched native forest or conventional linear result. It tunes the same two model settings within its fixed treatment, without searching treatments. There are 28 paired blocks. The major outcome counts are relative to conventional preprocessing, with the previously declared practical harm threshold.

| Arm | Blocks | Harm | Benefit | Clean unnecessary interventions |
| --- | ---: | ---: | ---: | ---: |
| Estimator-aware | 28 | 3 | 3 | 0 |
| Always-native, forest only | 14 | 3 | 3 | 0 |
| Conventional | 28 | 0 | 0 | 2 |
| Rule-based | 28 | 0 | 0 | 4 |
| Highest mean | 28 | 4 | 6 | 0 |
| Guarded | 28 | 3 | 6 | 0 |

The guard abstained on 25/28 blocks, including all forests. Its three different choices were beneficial linear MNAR cases. Across two seeds, its exact policy-and-grid choice was stable in 4/7 forest and 6/7 linear cases. The estimator-aware arm had the same stability rates. Among abstained blocks, the retrospectively scored highest-mean selector would have suffered one practically meaningful loss against fallback and offered zero practically meaningful gains against fallback under the declared cutoffs. This is a comparison with a fitted alternate selector, not an outer oracle.

Halving or doubling the practical margin left the original three adoptions unchanged. Removing one fold at a time, without refitting or changing the trained models, produced adoption in 16/140 perturbations, compared with 3/28 full-fold blocks. The discrete 80% rule changes at different numbers of folds. This sensitivity check does not isolate training sample-size effects or validate the threshold.

In six scalar-timed development blocks, guarded selection averaged 3.198 s versus 0.663 s for the estimator-aware selector, with 270 versus 60 model fits. Timing covers selection, not ingestion or final scoring. The default product selector remains highest mean. The research recommendation is to favor the cheaper baseline for operational comparisons, preserve guarded selection as an experimental arm, and avoid threshold tuning from this small study. [Paired rows](SIMPLE_BASELINE_RESULTS.csv) · [Timing rows](TIMING_RAW.csv)
