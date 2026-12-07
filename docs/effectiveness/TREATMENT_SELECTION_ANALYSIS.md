# Treatment selection effectiveness

The guard abstained in **25 of 28** estimator/split blocks. It kept native handling in every forest block and admitted Doctor treatment in three linear MNAR blocks. It made no extra treatment choice in the clean control. These findings reflect high conservatism. They do not establish that the rule avoids harm.

| Estimator | Selector | Harm vs conventional | Benefit vs conventional | Same policy and grid setting across seeds |
| --- | --- | ---: | ---: | ---: |
| Forest | Highest mean | 3/14 | 3/14 | 3/7 |
| Forest | Guarded | 3/14 | 3/14 | 4/7 |
| Linear | Highest mean | 1/14 | 3/14 | 5/7 |
| Linear | Guarded | 0/14 | 3/14 | 6/7 |

The guard changed realized scores in only three blocks relative to highest mean. It improved one forest regression and one linear classification block and worsened one forest classification block. The improvement on linear harm is one event in a repeated, development-only comparison. The bounded Doctor arm by itself had one harmful forest and one harmful linear result versus conventional. That arm is distinct from the existing selector, which can choose among treatments. Exact same-environment re-scoring matched in 28/28 guarded blocks.

Retrospective regret in the raw analysis uses the best recorded outer outcome among comparable arm choices. This is a descriptive upper envelope. It gives no deployable oracle and never influenced selection. [Development results](DEVELOPMENT_BENCHMARK_RESULTS.csv) · [Paired raw summaries](DEVELOPMENT_ANALYSIS_RAW.json)
