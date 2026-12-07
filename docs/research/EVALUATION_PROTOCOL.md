# Evaluation protocol

1. Create a dataset fingerprint and outer train/test positions using one declared random, grouped or chronological split. Split construction can inspect target classes for stratification and structural duplicate checks can inspect feature hashes. Neither step selects a learner.
2. Explore the development partition. Research exploration uses missingness and structural clone findings. Users must assess prediction-time availability separately and can exclude known inadmissible features when creating the experiment.
3. Freeze on development rows. For each policy and depth and each inner fold, infer feature types, diagnose and fit any remediation, fit preprocessing and train a fresh fixed-seed RandomForest. Scale of the search is bounded to two depths and four policies. Classifiers maximize mean balanced accuracy and regressors minimize mean MAE. Stable candidate order breaks ties.
4. Score with the chosen configuration once. Refit on the development set using the selected policy. Serve subsequent final requests from the durable result. Export captures the completed run and replay checks it against the recorded evidence.

Grouped split units remain disjoint. Chronological folds require strict time ordering and keep repeated timestamps together. The implementation rejects insufficient class coverage and checks exact feature-record hashes across boundaries. Model columns exclude the group or time key and declared exclusions. Near duplicates, hidden entities, and mislabeled provenance require additional review.

This is one outer holdout around nested selection, with up to five inner folds. There is no outer cross-validation loop in the interactive Research Mode. The pilot uses a predeclared holdout for each dataset case. Feature availability errors cannot be solved by partitioning alone.
