# Reproducing every result

Run signature of this run: `22e3bf069b9431e4381e` (mode `full`, S4 scope `all`).

1. Environment: `conda env create -f env/environment.yml` (exact versions used: `environment/pip_freeze.txt`,
   `environment/conda_env_export.yml`; hardware: `environment/system_info.json`).
2. Code: unzip `source_code.zip` into a folder (this is `raghav_rhpy/`).
3. Inputs: copy the files listed in `datasets/input_inventory.json` into `project/inputs/`; verify them with
   `CHECKSUMS_sha256.csv` (kind = input).
4. Configuration: `configs/run_config.yaml` -> `config/run_config.yaml` (keep `config_overrides` unchanged, the
   run signature above must be reproduced; the driver prints it at start).
5. Full pipeline from scratch: `bash scripts/start.sh` (or `bash scripts/run_foreground.sh`).
   * Dataset preparation: stages `prepare_s2`, `leakage_and_split`, `s4_structures` (rhpy_seq/pipeline.py,
     rhpy_seq/datasets.py, rhpy_seq/labels.py).
   * Training / validation / model selection: stages `train_pass` ... `freeze_prob_smoothing`
     (rhpy_seq/pipeline.py, selection.py, probsmooth.py).  Thresholds, models and the strip-smoothing method are
     chosen on S2 only.
   * Prediction: `s4_predict` (rhpy_seq/predict.py; sequence only).
   * Neighbour lists and rHpy: `neighbour_lists`, `nonredundant`, `rhpy` (rhpy_seq/kaggle_stages.py,
     probsmooth_apply.py, rhpy_compute.py, menv_tables.py).
   * Evaluation: `s4_evaluate`, `compare_rhpy`, `exp1_baselines` ... `exp5_robustness` (src/rhpy_hpc/).
6. Re-use the released checkpoints instead of training: copy `model_checkpoints/*` into
   `project/models/final/` and `fit_report.json` into `project/models/candidates/`, copy `datasets/s2_split.csv`
   into `project/datasets/`, then run.  Training stages detect the frozen bundle and do not retrain.
7. Re-run only the evaluation: `bash scripts/start.sh --redo-from compare_rhpy`.
