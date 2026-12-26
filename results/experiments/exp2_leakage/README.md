# Experiment 2 - data-leakage audit

* `leakage_checks.csv` -- every check with PASS / WARN / FAIL / MANUAL / INFO and its evidence.
* `per_chain_identity_to_training.csv` -- per evaluation chain: max identity (coverage >= 50%) to S2 train (fit + calibration), validation and all S2; best hit; 30 % cluster inside the test set.
* `identity_controlled_metrics.csv` -- headline metrics on evaluation chains below each identity threshold (PDB-bootstrap 95 % CIs).  The strict, homology-controlled number is the `< 30%` row.
* `metrics_by_identity_bin.csv`; `eval_vs_s2_top20_hits.csv.gz` (20 best S2 hits per evaluation chain).
* identity method: mmseqs2 13-45111+ds-2 -s 7.5.
* MANUAL items must be confirmed by you (e.g. the training data of the RSA predictor).
