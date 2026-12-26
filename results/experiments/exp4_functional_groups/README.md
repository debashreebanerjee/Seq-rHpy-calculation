# Experiment 4 - functional-group-level evaluation

* `TABLE_pipeline_by_group_type.csv` -- the paper table: per group type n (groups / chains / PDB entries), Pearson, Spearman, MAE, RMSE, bias with PDB-bootstrap 95 % CIs.
* `metrics_by_group_type_all_methods.csv` -- the same for every method (baselines, learned, null, oracle).
* `metrics_by_residue_type_all_methods.csv`, `metrics_by_residue_and_group_pipeline.csv` -- finer strata.
* `pipeline_minus_method_by_group_paired.csv` -- per group type, paired bootstrap of pipeline minus method.
* `value_spread_by_group_type.csv` -- SD of the actual values per group (a narrow range limits r).
* Figures: Pearson / MAE / bias by group type with 95 % CIs.
