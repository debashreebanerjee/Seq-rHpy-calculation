# rHpy from sequence -- results summary

created 2026-12-13 15:48:48 | mode `full` | S4 scope `all` | run signature `22e3bf069b9431e4381e`

## Chosen models (selected on S2 validation only; S4 never used)

* residue-pair model: **B** | atom-pair model: **D2cum** | expected-weight method: **A** | strip-smoothing method (rHpy lists): **A**
* rule: simplest candidate whose paired PDB-grouped bootstrap score difference to the best has a 95% interval including 0; scores: residue = mean AP(<=4.55, <=4.75); atom = mean AP(inner, cumulative <=4.75) at natural prevalence; smoothing = per-atom summed expected-weight MAE
* thresholds: atom_cumulative_le_4p75 = 0.3291, atom_inner = 0.3321, atom_transition = 0.1238, baseline_A_cal_le_4p55 = 0.3596, baseline_A_raw_le_4p55 = 0.9302, candidate_tau = 0.0019, residue_le_4p55 = 0.3816, residue_le_4p75 = 0.3833

## S2 validation -- selected residue model (calibrated)

| task | prevalence | average_precision | roc_auc | threshold | precision | recall | f1 | mcc | brier | ece |
|---|---|---|---|---|---|---|---|---|---|---|
| residue_le_4p55 | 0.027 | 0.808 | 0.977 | 0.382 | 0.824 | 0.689 | 0.750 | 0.747 | 0.010 | 0.000 |
| residue_le_4p75 | 0.028 | 0.817 | 0.977 | 0.383 | 0.835 | 0.688 | 0.755 | 0.752 | 0.010 | 0.001 |

## S4 external test -- contact prediction (frozen thresholds)

| task | prevalence | average_precision_hist | roc_auc_hist | frozen_threshold | precision | recall | f1 | mcc | brier | ece_20_fixed_bins |
|---|---|---|---|---|---|---|---|---|---|---|
| residue_le_4p55_selected | 0.026 | 0.827 | 0.982 | 0.382 | 0.828 | 0.716 | 0.768 | 0.764 | 0.009 | 0.001 |
| residue_le_4p75_selected | 0.028 | 0.836 | 0.982 | 0.383 | 0.841 | 0.715 | 0.772 | 0.769 | 0.009 | 0.001 |
| residue_le_4p55_baselineA_raw | 0.026 | 0.803 | 0.977 | 0.930 | 0.811 | 0.685 | 0.743 | 0.739 | 0.043 | 0.098 |
| residue_le_4p55_baselineA_cal | 0.026 | 0.799 | 0.977 | 0.360 | 0.815 | 0.682 | 0.743 | 0.739 | 0.010 | 0.001 |
| atom_inner_le_4p55 | 0.004 | 0.700 | 0.957 | 0.332 | 0.796 | 0.577 | 0.669 | 0.676 | 0.002 | 0.000 |
| atom_cumulative_le_4p75 | 0.005 | 0.694 | 0.953 | 0.329 | 0.797 | 0.564 | 0.660 | 0.669 | 0.002 | 0.000 |
| atom_transition_strip | 0.001 | 0.166 | 0.928 | 0.124 | 0.229 | 0.295 | 0.258 | 0.259 | 0.001 | 0.000 |

## Predicted vs actual rHpy (headline = `predicted`)

* n = 12279608 functional groups, 14902 chains, 7922 PDB entries
* Pearson r = **0.523** (95 % CI [0.522, 0.525]), Spearman = 0.503, R2 = 0.167, MAE = **0.183** (95 % CI [0.183, 0.183]), RMSE = 0.232, bias = 0.036

| variant | n | pearson_r | spearman_rho | R2 | MAE | RMSE | bias |
|---|---|---|---|---|---|---|---|
| predicted | 12279608 | 0.523 | 0.503 | 0.167 | 0.183 | 0.232 | 0.036 |
| predicted_gauss | 12279608 | 0.520 | 0.500 | 0.152 | 0.184 | 0.234 | 0.036 |
| predicted_redundant | 12279608 | 0.472 | 0.446 | -0.679 | 0.265 | 0.329 | 0.183 |
| predicted_actualBF | 12279608 | 0.747 | 0.743 | 0.536 | 0.122 | 0.173 | -0.019 |
| oracle_contacts | 12195947 | 0.708 | 0.672 | 0.379 | 0.153 | 0.200 | 0.070 |
| oracle_contacts_actualBF | 12195947 | 0.925 | 0.928 | 0.844 | 0.061 | 0.100 | 0.020 |
| null_rhpy_1 | 12279608 | - | - | -5.142 | 0.578 | 0.630 | 0.577 |
| cv_calibrated | 12279608 | 0.586 | 0.557 | 0.344 | 0.162 | 0.206 | 0.000 |

Variants starting with `oracle_` or ending in `_actualBF` use structure-derived quantities (diagnostics only); `cv_calibrated` uses actual values of other folds (never the headline).

## Experiments

* **Exp 1 baselines**: pipeline r = 0.523; best baseline Random forest, sequence + predicted RSA r = 0.612; pipeline significantly better (Pearson, paired bootstrap) than: ['training-fold global mean', 'amino-acid-specific mean', 'functional-group-type mean', '(amino acid, group) mean', 'Random forest, sequence features', 'gradient boosting (xgboost), sequence features', 'MLP, one-hot sequence window']
* **Exp 2 leakage**: check status counts {'PASS': 8, 'WARN': 2, 'INFO': 2, 'FAIL': 1, 'MANUAL': 1} (identity method: mmseqs2 13-45111+ds-2 -s 7.5); see exp2_leakage/leakage_checks.csv and identity_controlled_metrics.csv
* **Exp 3 ablation**: exp3_ablation/ablation_metrics.csv (oracle rows are diagnostics, not deployable)
* **Exp 4 functional groups**: best HP, worst CM; paper table exp4_functional_groups/TABLE_pipeline_by_group_type.csv
* **Exp 5 robustness**: effective sample size {'functional_groups': 12279608, 'chains': 14902, 'pdb_entries': 7922, 'identity_clusters_30': 3416}; jackknife Pearson range [0.523, 0.523]
* **Exp 6 reproducibility**: exp6_reproducibility/ (code, checkpoints, configs, environment, checksums)

## Where things are

* `01_model_selection/` (28 files)
* `02_contact_prediction_S4/` (9 files)
* `03_neighbour_lists/` (13 files)
* `04_rhpy_comparison/` (9 files)
* `exp1_baselines/` (8 files)
* `exp2_leakage/` (7 files)
* `exp3_ablation/` (7 files)
* `exp4_functional_groups/` (14 files)
* `exp5_robustness/` (18 files)
* `exp6_reproducibility/` (29 files)
* `figures/` (24 files)
* `logs_and_runtime/` (12 files)
