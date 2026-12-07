# Why the original corrupted synthetic result reversed

The seed-182 fixture generated 220 labels from one informative normal predictor plus noise. A Bernoulli 28% mask, drawn independently of values and labels, removed 56 signal values. The seed-17 split had 44/176 affected development rows and 12/44 affected outer rows. The observed positive rates for present/missing signal were .523/.432 in development and .563/.333 on the outer rows. These finite-sample differences coexist with the MCAR generator.

| Arm | Depth 4 inner mean | Depth 8 inner mean | Selected depth | Outer balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Native forest | .7330 | .7046 | 4 | .7955 |
| Conventional median | .7382 | .6922 | 4 | .7500 |
| Rule median | .7382 | .6922 | 4 | .7500 |
| Dataset Doctor | .7441 | .7373 | 4 | .7273 |

The bounded Doctor arm used the rule-only NullAdvisor. Mean is the first recommendation on roughly symmetric numeric data when the missingness is not flagged as target-linked. The benchmark tuned forest depth inside each fixed policy. It did not independently tune mean versus median versus indicator within the Doctor arm. Doctor beat native in two of five inner folds, tied in two, and lost in one. Its average advantage was 0.0111, then it lost 0.0682 on the inspected outer split.

Mean filling put all missing signals at 0.0539, with no explicit missing indicator. The development standard deviation shrank from 1.037 among observed values to 0.897 after filling. The native forest retained NaNs and could learn a missing-value route. It correctly classified 7/12 missing-signal rows and 28/32 observed-signal rows. Doctor got 5/12 and 27/32. Median got 5/12 and 28/32. The same tree count and selected depth rule out a depth difference as the explanation for this comparison. The imputation changed the model’s inputs and missing-value behavior. The evidence cannot identify how much of the loss came from that interaction versus the small outer sample or rule choice.

The pilot is exploratory only. Raw evidence includes exact partitions, predictions, fold scores, and fit decisions. Reproduce with `python -m tools.analyze_pilot_failure docs/effectiveness/PILOT_FAILURE_RAW.json`. [Raw pilot evidence](PILOT_FAILURE_RAW.json)
