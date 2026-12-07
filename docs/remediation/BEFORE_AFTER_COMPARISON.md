# Before and after comparison

The original independent suite reproduced 20 passes and seven failures at the starting commit. The unchanged audit suite passed all six defect assertions after remediation. The unchanged audit assertion for LEAK02 still asks the univariate scanner to flag joint XOR. The permanent suite replaces that requirement with an explicit, documented characterization of the same counterexample.

The four-dataset, five-seed, five-policy benchmark was rerun with the same code and input configuration. All 100 paired trial rows matched across dataset, seed, model policy, training and test row counts, and scored metrics. Wall time was excluded from the equality comparison. This verifies the audited fixed-policy comparison was preserved. It supplies no new evidence about the relative performance of complete automated, human, or provider-assisted workflows.

The CLI emitted 19 passing module gates both before and after remediation. The same local Chrome cleaning workflow passed after remediation. The versioned core experiment subprocess is tested independently using a recorded CSV and a median decision.
