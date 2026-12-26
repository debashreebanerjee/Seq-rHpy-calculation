# Result summaries

Small tables behind every number and figure of the manuscript. Local filesystem
paths and the machine name recorded in the provenance files were replaced by
`<PROJECT_ROOT>` and `<HOST>`; no other value was altered. Bulk predictions
(per-atom neighbour lists, per-group rHpy1 for all 12.3 million groups) are **not**
kept here; see the data availability statement of the manuscript.

| Folder | Contents |
| --- | --- |
| `00_SUMMARY.json`, `00_SUMMARY.md` | Run signature, chosen models, frozen thresholds, headline metrics |
| `model_selection/` | Candidate residue-pair and atom-pair models on the chains held out from the training dataset, calibration checks, accuracy by sequence separation |
| `contact_prediction/` | Contact-shell metrics on the test dataset, overall and by stratum |
| `rhpy_comparison/` | Agreement between predicted and structure-derived rHpy1: overall, by functional-group type, by predicted solvent accessibility, per chain |
| `experiments/exp1_baselines/` | Models trained directly on structure-derived rHpy1 values, grouped cross-validation |
| `experiments/exp2_leakage/` | Independence checks and identity-controlled evaluation |
| `experiments/exp3_ablation/` | Contribution of each predicted quantity |
| `experiments/exp4_functional_groups/` | Per-group-type results for every method |
| `experiments/exp5_robustness/` | Stratified metrics, bootstrap and leave-one-entry-out checks |
| `experiments/exp6_reproducibility/` | Checksums, configuration and environment of the run |

## A note on `experiments/exp6_reproducibility/REPRODUCE.md`

That file is an artifact written by the pipeline itself at the end of the run
(`src/rhpy_hpc/paper/repro.py`). It describes the layout of the self-contained
reproducibility bundle that the script assembles, so the paths it names
(`environment/`, `datasets/`, `configs/`, `source_code.zip`) are paths *inside
that bundle*, not paths in this repository. They will not resolve against a
clone, and are not meant to. It is kept here unchanged because it records the
run signature and the exact steps the run reported.

To reproduce the pipeline from this repository, follow the instructions in the
top-level `README.md` instead; the equivalents of the bundle paths are `env/`,
`config/`, `src/` and `tests/`.
