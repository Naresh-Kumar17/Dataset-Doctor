# Final development decision

No new algorithm changes are justified by the archived study. The estimator-aware selector matched guarded outcomes on 25/28 development blocks and had the same harm count, with far less search. Guarded treatment helped in three linear MNAR blocks, a result suitable for independent testing. The development study supports neither superiority nor a novelty claim.

Final evaluation now commits a persistent attempt ID and consumes eligibility before scoring. The successful result or failure is committed separately. An abrupt process exit leaves a durable unfinished reservation, prevents silent reruns and publishes no score. Once an operator verifies the worker stopped, the existing invalidate action closes the attempt and records an aborted event with the same ID. Controlled subprocess and concurrent lifecycle tests cover the boundary.

The methodology is frozen with a content hash, pinned implementation, explicit primary comparator, precision gate and executable handoff. Legacy Exploratory Mode remains as before. Linux replay was not executed on this host. Confirmatory data remains untouched and release approval remains withheld.

Final regression results were 379 permanent passes and 26 of 27 preserved independent passes. The unchanged XOR assertion remains the sole preserved failure. The frozen configuration and checkout hash verified locally. [Test evidence](UPDATED_TEST_RESULTS.json)
