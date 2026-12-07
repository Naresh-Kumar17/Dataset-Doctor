# Replay validation

Three synthetic research manifests were captured with the application interpreter, then replayed using an independently installed Windows CPython 3.14.7 environment. The fresh environment used the repository's Windows constraints for the Python replay packages. Core versions included NumPy 2.5.2, pandas 3.0.5, scikit-learn 1.9.1 and SciPy 1.18.1.

| Outer split | Observed replay balanced accuracy |
| --- | ---: |
| Random | 0.4547619047619048 |
| Group | 0.5 |
| Chronological | 0.5277777777777778 |

All three reproduced partition IDs, selected configurations, fit traces, feature names, transformed fitting matrix and forest digests, output predictions and scores. The synthetic fixture target is intentionally unrelated to its features. Exact equality is enforced in this protocol version. Changing versions, input fingerprints, or declared split IDs fails replay; the suite also exercises missing manifest fields.

Run `python -m tools.validate_research_replay capture <directory>` in the source environment and `python -m tools.validate_research_replay replay <directory>` in a fresh environment with matching versions. Research artifacts describe a full fit/evaluation recipe and remain distinct from the prior cleaning scripts. The JSON is data, not executable Python. No Linux runtime was available and no cross-platform parity is claimed. Platform-dependent floating point and CSV inference continue to require verification.

Separate negative replay assertions rejected an altered scikit-learn version and unsupported task metadata. These check the compatibility and task gates without modifying the captured artifacts.
