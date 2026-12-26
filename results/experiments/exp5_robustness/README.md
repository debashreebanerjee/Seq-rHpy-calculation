# Experiment 5 - robustness and generalisation

* effective sample size: {'functional_groups': 12279608, 'chains': 14902, 'pdb_entries': 7922, 'identity_clusters_30': 3416}
* `headline_by_bootstrap_unit.csv` -- headline with CIs from resampling PDB entries, 30 % identity clusters, and chains.
* `per_chain_metrics.csv`, `chain_level_summary.csv` -- one value per protein chain (each protein counts once).
* `metrics_by_stratum.csv` -- by length, identity to training, resolution, experimental method, protein class (RCSB keywords), Pfam family, predicted RSA.
* `identity_sensitivity.csv` -- headline after removing chains at / above each identity to training.
* `leave_one_pdb_out.csv` -- jackknife: influence of each protein.
* `ci_width_vs_number_of_proteins.csv` -- how many more MENV-annotated proteins are needed for a target CI width.
* RCSB metadata available.
