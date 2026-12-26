# Experiment 1 - baselines

* `baseline_metrics.csv` -- every method on the same functional groups: Pearson, Spearman, R2, MAE, RMSE, bias with PDB-bootstrap 95 % CIs (`*_lo`, `*_hi`).
* `pipeline_minus_baseline_paired.csv` -- paired bootstrap of pipeline minus baseline (delta_pearson_r > 0 and delta_MAE < 0 favour the pipeline; `p_*` two-sided bootstrap p-values).
* `out_of_fold_predictions.parquet` -- every prediction; `cv_fold_assignment.csv` -- folds (grouped by PDB entry and 30 % identity cluster).
* Learned baselines see actual rHpy of OTHER proteins through CV; the pipeline uses no rHpy labels.
* Learned models are fitted on at most 500000 randomly sampled training-fold rows per fold (means use all rows); predictions cover every test row.
* Fixed hyper-parameters (no tuning on the test folds): RF 300 trees / min leaf 5 / max_features 0.33; XGBoost 600 trees / depth 6 / lr 0.05; MLP 256-64 (standardised inputs and target, L2 1e-2, early stopping, predictions clipped to the training-target range).
* ESM-2 baseline: last-layer residue embeddings reduced to 64 dimensions by a PCA fitted (without labels) on a sample of evaluation chains, + group type.
