# Experiment 3 - ablation

* `ablation_metrics.csv` -- every configuration with PDB-bootstrap 95 % CIs, in three families:
  * **physics (label-free)** -- the deployable pipeline with one ingredient replaced by its type mean (type means of the PREDICTED values, cross-fitted: computed from the chains of the other CV folds, see `type_means_cross_fitted.csv`);
  * **learned (grouped CV)** -- LightGBM on growing feature sets (sequence; + neighbours; + burial; full; + physics rHpy);
  * **ORACLE diagnostic** -- uses the S4 structure or the actual BF.  These are upper bounds / an error decomposition and must NOT be presented as the performance of the sequence-only model.
* `ablation_minus_full_pipeline_paired.csv` -- configuration minus the full pipeline, paired bootstrap.
* type means: type means of PREDICTED values, cross-fitted over the Experiment-1 folds (other folds only)
