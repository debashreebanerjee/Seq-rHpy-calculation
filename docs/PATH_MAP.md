# Where each file ended up

The documents in `docs/` were written against the layout of the original working
directory, where results, scripts and sources sat together in one tree. For this
repository the files were grouped into `src/`, `results/`, `scripts/` and `config/`,
so a document may name a file without a path, or with its old one. Nothing was
renamed; only the folders changed.

The table resolves every such name to its path here. It is generated from the file
tree, so it stays correct as long as the tree does.

| Named in the documentation as | Path in this repository |
| --- | --- |
| `configs/run_config.yaml` | `config/run_config.yaml` |
| `README_CODE_AUDIT.md` | `docs/README_CODE_AUDIT.md` |
| `README_DATASET_AND_LEAKAGE.md` | `docs/README_DATASET_AND_LEAKAGE.md` |
| `README_SMOOTHING_METHOD.md` | `docs/README_SMOOTHING_METHOD.md` |
| `00_SUMMARY.json` | `results/00_SUMMARY.json` |
| `00_SUMMARY.md` | `results/00_SUMMARY.md` |
| `RESULTS/00_SUMMARY.md` | `results/00_SUMMARY.md` |
| `s4_bootstrap_ci.csv` | `results/contact_prediction/s4_bootstrap_ci.csv` |
| `s4_evaluation_summary.json` | `results/contact_prediction/s4_evaluation_summary.json` |
| `s4_histogram_vs_exact_ap_check.csv` | `results/contact_prediction/s4_histogram_vs_exact_ap_check.csv` |
| `s4_metrics_by_stratum.csv` | `results/contact_prediction/s4_metrics_by_stratum.csv` |
| `baseline_metrics.csv` | `results/experiments/exp1_baselines/baseline_metrics.csv` |
| `cv_fold_assignment.csv` | `results/experiments/exp1_baselines/cv_fold_assignment.csv` |
| `pipeline_minus_baseline_paired.csv` | `results/experiments/exp1_baselines/pipeline_minus_baseline_paired.csv` |
| `identity_controlled_metrics.csv` | `results/experiments/exp2_leakage/identity_controlled_metrics.csv` |
| `leakage_checks.csv` | `results/experiments/exp2_leakage/leakage_checks.csv` |
| `metrics_by_identity_bin.csv` | `results/experiments/exp2_leakage/metrics_by_identity_bin.csv` |
| `ablation_metrics.csv` | `results/experiments/exp3_ablation/ablation_metrics.csv` |
| `ablation_minus_full_pipeline_paired.csv` | `results/experiments/exp3_ablation/ablation_minus_full_pipeline_paired.csv` |
| `type_means_cross_fitted.csv` | `results/experiments/exp3_ablation/type_means_cross_fitted.csv` |
| `TABLE_pipeline_by_group_type.csv` | `results/experiments/exp4_functional_groups/TABLE_pipeline_by_group_type.csv` |
| `metrics_by_group_type_all_methods.csv` | `results/experiments/exp4_functional_groups/metrics_by_group_type_all_methods.csv` |
| `metrics_by_residue_and_group_pipeline.csv` | `results/experiments/exp4_functional_groups/metrics_by_residue_and_group_pipeline.csv` |
| `metrics_by_residue_type_all_methods.csv` | `results/experiments/exp4_functional_groups/metrics_by_residue_type_all_methods.csv` |
| `pipeline_minus_method_by_group_paired.csv` | `results/experiments/exp4_functional_groups/pipeline_minus_method_by_group_paired.csv` |
| `value_spread_by_group_type.csv` | `results/experiments/exp4_functional_groups/value_spread_by_group_type.csv` |
| `chain_level_summary.csv` | `results/experiments/exp5_robustness/chain_level_summary.csv` |
| `ci_width_vs_number_of_proteins.csv` | `results/experiments/exp5_robustness/ci_width_vs_number_of_proteins.csv` |
| `headline_by_bootstrap_unit.csv` | `results/experiments/exp5_robustness/headline_by_bootstrap_unit.csv` |
| `identity_sensitivity.csv` | `results/experiments/exp5_robustness/identity_sensitivity.csv` |
| `leave_one_pdb_out.csv` | `results/experiments/exp5_robustness/leave_one_pdb_out.csv` |
| `metrics_by_stratum.csv` | `results/experiments/exp5_robustness/metrics_by_stratum.csv` |
| `CHECKSUMS_sha256.csv` | `results/experiments/exp6_reproducibility/CHECKSUMS_sha256.csv` |
| `REPRODUCE.md` | `results/experiments/exp6_reproducibility/REPRODUCE.md` |
| `experiments/exp6_reproducibility/REPRODUCE.md` | `results/experiments/exp6_reproducibility/REPRODUCE.md` |
| `datasets/input_inventory.json` | `results/experiments/exp6_reproducibility/input_inventory.json` |
| `datasets/s2_id_recovery.json` | `results/experiments/exp6_reproducibility/s2_id_recovery.json` |
| `datasets/s2_removed_chains.csv` | `results/experiments/exp6_reproducibility/s2_removed_chains.csv` |
| `environment/system_info.json` | `results/experiments/exp6_reproducibility/system_info.json` |
| `validation_results/atom_by_separation.csv` | `results/model_selection/atom_by_separation.csv` |
| `atom_system_comparison.csv` | `results/model_selection/atom_system_comparison.csv` |
| `frozen_thresholds.csv` | `results/model_selection/frozen_thresholds.csv` |
| `group_aggregation_provisional_groups.csv` | `results/model_selection/group_aggregation_provisional_groups.csv` |
| `validation_results/group_aggregation_provisional_groups.csv` | `results/model_selection/group_aggregation_provisional_groups.csv` |
| `validation_results/smoothing_comparison.csv` | `results/model_selection/smoothing_comparison.csv` |
| `smoothing_expected_weight_calibration.csv` | `results/model_selection/smoothing_expected_weight_calibration.csv` |
| `unfiltered_comparator.csv` | `results/model_selection/unfiltered_comparator.csv` |
| `SCORE_SUMMARY.json` | `results/rhpy_comparison/SCORE_SUMMARY.json` |
| `by_group_type.csv` | `results/rhpy_comparison/by_group_type.csv` |
| `by_predicted_rsa.csv` | `results/rhpy_comparison/by_predicted_rsa.csv` |
| `by_residue_and_group.csv` | `results/rhpy_comparison/by_residue_and_group.csv` |
| `other_targets.csv` | `results/rhpy_comparison/other_targets.csv` |
| `overall.csv` | `results/rhpy_comparison/overall.csv` |
| `per_chain.csv` | `results/rhpy_comparison/per_chain.csv` |
| `setup_env.sh` | `scripts/setup_env.sh` |
| `start.sh` | `scripts/start.sh` |
| `status.sh` | `scripts/status.sh` |
| `stop.sh` | `scripts/stop.sh` |
| `config.py` | `src/rhpy_seq/config.py` |
| `predict.py` | `src/rhpy_seq/predict.py` |
| `rhpy_interface.py` | `src/rhpy_seq/rhpy_interface.py` |
| `sanity.py` | `src/rhpy_seq/sanity.py` |
| `smoothing.py` | `src/rhpy_seq/smoothing.py` |
| `switching.py` | `src/rhpy_seq/switching.py` |

Names that do not appear above belong to one of three groups, and are absent from a
clone on purpose:

* **Run-time output** — `project/`, `RESULTS/`, `EXPERIMENTS/`, `logs/` and the files
  beneath them are produced by a run and are not committed (see `.gitignore`). The
  summaries worth keeping were copied into `results/`.
* **Pipeline input** — `s4_deduplicated.fasta`, `menv_results.json`,
  `rsa_predictions_raw.json` and the MENV draft are not distributed here; see
  `inputs/PUT_YOUR_4_INPUT_FILES_HERE.txt` and the data availability statement.
* **The original author's environment** — Google Drive paths, Colab notebook names and
  the numbered exploratory scripts (`12_train_validate_test_lightgbm.py` and the like)
  described in `docs/README_CODE_AUDIT.md`. That document is a record of what the
  earlier code did; those scripts were superseded by `src/rhpy_seq/` and are not part
  of this repository.
