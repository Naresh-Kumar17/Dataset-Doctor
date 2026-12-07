# Statistical analysis

Results are paired by case, estimator family, and seed. The raw outputs report signed absolute gains and relative gains versus conventional. The analysis first averages relative gain within a dataset family and then weights the four families equally. The four nonlinear scenarios share their underlying table, and the two seeds reuse cases. Neither seeds nor the 182 arm rows provide independent sampling units.

The predeclared outcomes are balanced accuracy and MAE, with harm and benefit defined by a practical margin. We report raw metric contrasts within task units and family-weighted relative contrasts descriptively. Classification and regression absolute effects are never averaged together. Retrospective per-block regrets are reported separately. No p-values, independence-based confidence intervals, post hoc significance or superiority claims are reported. A new study needs independent cohorts and an analysis that accounts for paired outer results and the exploratory comparisons. [Bates, Hastie and Tibshirani](https://arxiv.org/abs/2104.00673)

## Provenance characterization

| Method | Precision | Recall with abstention counted as unflagged | False-positive rate | False-negative or abstained-positive rate | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Statistical association | .60 | 1.00 | .67 | .00 | 0/12 |
| Declared provenance | .80 | .67 | .17 | .33 | 4/12 |
| Combined conservative assessment | .80 | .67 | .17 | .33 | 7/12 |

These twelve scenarios reuse identical tables paired under changed admissibility. A bounded four-cell interaction screen flags the XOR association even when valid. Incorrect declarations cause a false flag and leave another true leak unconfirmed. The combined assessment sends more cases to review with no precision or recall gain on these fixtures. Statistical flags are suspicions and errors here are defined relative to constructed admissibility ground truth, not production incident detection. [Provenance rows](PROVENANCE_BENCHMARK_RESULTS.csv)
