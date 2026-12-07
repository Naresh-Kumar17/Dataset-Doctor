# Provenance effectiveness

Each row reports counts across six genuinely inadmissible and six admissible scenarios. The decision space includes abstention explicitly.

| Approach | Inadmissible flag / clear / abstain | Admissible flag / clear / abstain | Precision among flags | Recall counting abstentions as missed |
| --- | --- | --- | ---: | ---: |
| Statistical | 6 / 0 / 0 | 4 / 2 / 0 | .60 | 1.00 |
| Provenance only | 4 / 1 / 1 | 1 / 2 / 3 | .80 | .67 |
| Combined | 4 / 0 / 2 | 1 / 0 / 5 | .80 | .67 |

Exact and XOR relationships generated flags even for admissible features. Provenance alone cleared one true leak after a false availability declaration. The combined rule instead abstained when that assertion conflicted with the association signal. A false declaration of unavailability produced a false flag under both provenance approaches. Unknown provenance increased abstentions, and an entity annotation alone did not prove leakage. The combined arm requested three more reviews than provenance alone and achieved the same flagged precision and recall.

This is a small paired characterization. Several scenarios have identical tables by design. Feature availability requires independent verification, and the screen output is a hypothesis. The evidence supports a separate provenance study contrasting flags and human review load against an independently adjudicated source, rather than a claim of general leakage accuracy. [All 36 decisions](../effectiveness/PROVENANCE_BENCHMARK_RESULTS.csv)
