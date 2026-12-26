"""Paper experiments (run by the driver after the rHpy comparison):

  exp2_leakage     Experiment 2  data-leakage audit + identity-controlled evaluation
  esm_embeddings   (helper)      ESM-2 residue embeddings of the evaluation chains (neural-network baseline)
  exp1_baselines   Experiment 1  baselines (global / amino-acid / group means, RF, XGBoost, neural networks)
  exp3_ablation    Experiment 3  ablation (sequence / + neighbours / + burial / full; oracle diagnostics)
  exp4_groups      Experiment 4  functional-group-level evaluation with PDB-bootstrap CIs
  exp5_robustness  Experiment 5  robustness: length, identity, resolution, family strata; cluster bootstrap
  exp6_repro       Experiment 6  reproducibility package (code, checkpoints, configs, environment, checksums)

All results are written to RESULTS/expN_*/ (CSV + JSON + figures + a short README.md per experiment).
"""
