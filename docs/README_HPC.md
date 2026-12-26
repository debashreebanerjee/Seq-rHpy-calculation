# rHpy from sequence — single Linux machine version (`raghav_rhpy`)

This is the conversion of the Colab notebook `Sequence_to_rHpy_COLAB (3).ipynb` for **one Linux machine with
16-20 CPUs, no GPU and no job scheduler**, where the code and all data stay on that machine and the machine is always on.
It runs **from scratch in an empty folder**:
1. you provide four input files;
2. you start one command;
3. the pipeline runs in the background until everything is finished — S2 training → frozen models → S4 prediction
   → neighbour lists → rHpy → comparison with your MENV values → the six paper experiments;
4. if it crashes (for example out of memory), it restarts itself and never recomputes finished work.

**Distance cut-offs: inner ≤ 4.55 Å, strip 4.55–4.75 Å** (changed from 4.25/4.45 everywhere: labels, training,
switching weight w(d) = 1 − 3t² + 2t³ with t = (d − 4.55)/0.20, strip bins 4.55-4.60-4.65-4.70-4.75, neighbour
lists, rHpy, the MENV Gaussian, file and column names such as `S4_neighbours_0_to_4p55`). The run prints the
cut-offs at start and stops if the configuration and the code ever disagree.

---

## 0. Exact commands (everything you need)

Copy-paste these in a terminal on the machine. `<...>` means "your path".

```bash
# --- 1. unpack the code (creates ~/raghav_rhpy; use another folder if you prefer) ---------------------------
cd ~
unzip -o <path>/raghav_rhpy_hpc.zip
cd ~/raghav_rhpy

# --- 2. put your 4 input files into raghav_rhpy/inputs/ ---------------------------------------------------
cp <path>/s4_deduplicated.fasta          inputs/
cp "<path>/MENV_Calculation_Draft(1).docx" inputs/
cp <path>/rsa_predictions_raw.json       inputs/
cp <path>/menv_results.json              inputs/
ls -lh inputs/                            # the 4 files must be listed

# --- 3. one-time set-up of the Python environment (needs internet, 10-20 min) -----------------------------
bash scripts/setup_env.sh                 # ends with "89 passed" and "environment ready"

# --- 4. optional but recommended: 20-40 min test on synthetic proteins -----------------------------------
bash scripts/smoke_test.sh                # must end with "SMOKE TEST PASSED"

# --- 5. start the real run in the background ---------------------------------------------------------------
bash scripts/start.sh

# --- 6. check on it whenever you like (you can close the terminal / log out) ------------------------------
bash scripts/status.sh                    # stage table, running or not, CPU load, RAM, last log lines
tail -f logs/run_latest.log               # live log (Ctrl-C only stops watching, not the run)

# --- when it is finished -----------------------------------------------------------------------------------
cat RESULTS/00_SUMMARY.md                 # chosen models, thresholds, F1, rHpy headline, experiments
```

Other commands you may need:

```bash
bash scripts/stop.sh                              # stop the background run (finished work is kept)
bash scripts/start.sh                             # resume after stop / reboot / a fixed error
bash scripts/start.sh --redo-from compare_rhpy    # recompute one stage and everything after it
bash scripts/run_foreground.sh                    # run in this terminal instead (e.g. inside tmux); Ctrl-C stops
bash scripts/prefetch.sh                          # optional: download all PDB files / ESM-2 weights up front
```

It is finished when `bash scripts/status.sh` shows `PIPELINE COMPLETE` (the file `project/state/COMPLETE` exists).

---

## 1. What you provide (and nothing else)

| File (in `raghav_rhpy/inputs/`) | What it is | Used for |
|---|---|---|
| `s4_deduplicated.fasta` | the S4 chains, headers like `>12CA_A` | the chains that are predicted and evaluated |
| `MENV_Calculation_Draft(1).docx` (any `*MENV*.docx`) | the MENV document; its **Table S2** lists the S2 PDB IDs | the training set: the S2 structures are downloaded from RCSB, labelled, split and used for training |
| `rsa_predictions_raw.json` | predicted RSA of every S4 chain, from your separate RSA predictor | the burial term BF = 1 − RSA of rHpy |
| `menv_results.json` | actual MENV rHpy that you computed on (all available) S4 chains from their structures | **only** the comparison and the experiments (never training or model selection) |

Everything else (`project/` working folder, downloaded PDB files, ESM-2 weights, models, predictions, `RESULTS/`)
is created by the pipeline. File names may differ as long as they match `*s4*.fasta` and `*MENV*.docx`, or set
the exact names in `config/run_config.yaml → inputs:`.

Expected formats:
* `rsa_predictions_raw.json`: `[{"id": "12CA_A", "true_pred": [0.31, 0.05, ...]}, ...]` or `{"12CA_A": [...]}`,
  one value per residue of the FASTA sequence; values outside [0, 1] are clipped.
* `menv_results.json`: `{"proteins": {"12CA_A": {"pdb_id": "12CA", "chain": "A", "residues": [{"fasta_pos": 1,
  "resname": "ALA", "groups": [{"group_no": 1, "group_type": "AM", "buried_fraction": 0.4, "rhpy": 0.93,
  "rfhp_protein": ..., "rfht_total": ...}]}]}}}`.
  * The keys must be the FASTA chain IDs.
  * The file is streamed, never loaded whole, so a multi-GB JSON is fine.
* MENV `.docx`: the PDB IDs in "Table S2" (up to "Table S4") are read as quoted 4-character codes, as in the notebook.

How the data flow (and why it is clean):
* **Training uses S2 only.** S2 entries whose PDB ID or exact chain sequence also occurs in the S4 FASTA are
  removed first. The rest is split into fit / calibration / validation, grouped by PDB entry and MMseqs2 30 %
  identity clusters. Models, thresholds and the strip smoothing are chosen on S2 validation and then frozen.
* **S4 is predicted from sequence only.** The S4 structures are downloaded only to score the contact predictions and
  for the "oracle" diagnostics.
* **`menv_results.json` is first read after everything is frozen** (stage `actual_rhpy`; before that only its chain
  IDs are listed). Experiment 2 checks and timestamps this.
* Because MENV was run on all S4 chains, **the evaluation set is the whole of S4**: up to ~15,000 chains and several
  million functional groups. All comparison / experiment code is written for that scale.

---

## 2. Folder layout

```
raghav_rhpy/
├── README_HPC.md              ← this file
├── inputs/                    ← YOUR 4 INPUT FILES
├── config/run_config.yaml     ← pipeline settings (cut-offs, CPU/RAM use, experiments, clean-up)
├── scripts/settings.sh        ← machine settings (conda or venv, restarts, CPU priority, keep-awake)
├── scripts/setup_env.sh       ← once: Python environment (CPU-only PyTorch, ESM, LightGBM, MMseqs2) + tests
├── scripts/smoke_test.sh      ← synthetic end-to-end test
├── scripts/start.sh           ← start / resume the run in the background
├── scripts/stop.sh            ← stop it
├── scripts/status.sh          ← progress
├── scripts/run_foreground.sh  ← run in the current terminal instead
├── scripts/prefetch.sh        ← optional up-front downloads
├── src/rhpy_seq/              ← scientific code (logic of the notebook; cut-offs 4.55 / 4.75)
├── src/rhpy_hpc/              ← driver, CPU-parallel workers, low-memory K11, clean-up, results, paper experiments
├── tests/                     ← 89 unit tests (+ test data) and tests/smoke/ (synthetic project generator)
├── env/                       ← environment.yml (conda) / requirements.txt (venv)
├── docs/                      ← the original method / audit / dataset READMEs (cut-offs updated)
├── project/                   ← created by the run: working folder (same layout as the old Drive folder)
├── RESULTS/                   ← created by the run: every important number / table / list / figure
└── logs/                      ← created by the run: run_<date>.log (+ run_latest.log link)
```

---

## 3. Set-up details

### 3.1 Python environment — `bash scripts/setup_env.sh`
* With **conda** installed (Anaconda / Miniconda / Miniforge): creates the env `rhpy` from `env/environment.yml`
  (Python 3.11, numpy, pandas, scipy, scikit-learn, LightGBM, XGBoost, Biopython, pyarrow, ijson, **MMseqs2**).
* Without conda: creates a Python **venv** in `raghav_rhpy/.venv` from `env/requirements.txt` (needs Python ≥ 3.10:
  `python3 --version`), and downloads the static MMseqs2 Linux binary into `project/checkpoints/bin`.
* Both install **CPU-only PyTorch** (no CUDA, much smaller) and `fair-esm`, print the versions and run the unit tests.

If something is missing on the machine: `sudo apt install python3-venv` (venv), or install Miniforge in your home
(`https://github.com/conda-forge/miniforge`) and re-run the script.

### 3.2 Machine settings — `scripts/settings.sh` (usually nothing to change)
| Setting | Meaning | Default |
|---|---|---|
| `ENV_KIND` | `conda`, `venv`, or `auto` | `auto` |
| `CONDA_ENV`, `CONDA_SH` | conda env name; path to `conda.sh` only if `conda` is not found in scripts | `rhpy`, empty |
| `MAX_RESTARTS` | automatic restarts after a crash | `5` |
| `NICE_LEVEL` | lower CPU priority so the machine stays usable (0 = normal) | `10` |
| `KEEP_AWAKE` | ask systemd not to suspend the machine while the run is active | `1` |

### 3.3 CPU and RAM use — `config/run_config.yaml → parallel:`
ESM-2 650M runs on the CPU. One process cannot use 16-20 cores well on one protein, so the per-chain work is spread
over several **worker processes** with a few threads each.

Results are identical to processing the chains one after another:
* every chain keeps its own random seed and writes its own file;
* afterwards the original sequential stage runs once, finds every chain done and writes the manifests as before.

| Setting | Meaning | Default |
|---|---|---|
| `cpus` | CPUs the run may use | `auto` = all; e.g. `16` to leave some free |
| `ram_gb` | RAM the run may use | `auto` = what is free at start |
| `threads_per_esm_worker` | PyTorch threads per ESM worker | `4` (→ 4-5 workers on 16-20 CPUs) |
| `esm_workers` | number of ESM workers | `auto` = min(cpus / threads, (RAM − 4 GB) / 5 GB) |
| `max_long_jobs` | chains > 600 residues need up to ~8 GB each: how many at the same time | `auto` |
| `cpu_workers` | processes for neighbour lists / File F / File G / oracle | `auto` |

The LightGBM model fits and the experiments use all `cpus` directly. If a worker is killed because RAM ran out, that
step automatically continues with one worker fewer. If the whole run crashes, `start.sh` restarts it (up to
`MAX_RESTARTS`).

Memory guide (ESM workers × ~4-8 GB, plus the main process):

| RAM | suggested |
|---|---|
| 32 GB | `esm_workers: 3`, `max_long_jobs: 1` |
| 64 GB | `auto` (≈ 4-5 workers) |
| ≥ 96 GB | `auto` |

The run prints its choice at start, e.g. `CPU parallelism: ESM 4 worker(s) x 4 thread(s) (<= 2 long chains at once)`.

### 3.4 Internet
The run downloads, the first time, the ESM-2 weights (~2.5 GB), the PDB files of all S2 and S4 entries (~15,000)
and RCSB metadata. If the connection is unreliable, run `bash scripts/prefetch.sh` first: it is safe to re-run and
skips existing files. If a structure stage finds missing files and no internet, it stops and says so; just run
`bash scripts/start.sh` again when the connection is back.

### 3.5 Keep the machine running
* The run survives closing the terminal and logging out (it is started with `setsid nohup`).
* With `KEEP_AWAKE=1` it asks systemd not to suspend the machine while it runs (`systemd-inhibit`, if your system
  allows it). Also disable automatic suspend in the power settings, especially on a laptop.
* After a **reboot**, just run `bash scripts/start.sh` again. To resume automatically after every reboot, add one
  line with `crontab -e`:
  `@reboot sleep 120 && cd $HOME/raghav_rhpy && bash scripts/start.sh`

---

## 4. How long it takes (rough estimates for 16-20 CPUs; measured values go to `project/reports/hpc_runtime.csv`)

| Part | Wall time (estimate) |
|---|---|
| downloads (first time) + S2 labels (7,188 entries) | 1–3 h |
| ESM-2 training pass on CPU, S2 fit + calibration (~9,400 chains, parallel workers) | 8–25 h |
| LightGBM fits (residue A/B/C, atom models, smoothing; all CPUs) | 4–12 h |
| S2 validation pass (~2,300 chains) + selection + strip smoothing | 3–8 h |
| S4 prediction on CPU, ~15,000 chains (parallel workers) | 20–60 h |
| S4 contact evaluation, neighbour lists, File F / G (parallel parts) | 3–10 h |
| actual rHpy, oracle, K11 comparison | 1–3 h |
| ESM-2 embeddings for the NN baseline (all S4) | 4–10 h (`stages: esm_embedding_baseline: false` skips it) |
| Experiments 1–6 on several million functional groups | 2–6 h |

So a fresh full run is roughly **3–6 days** on the CPU. The log prints an ETA for every parallel step, e.g.
`[parallel] s4_predict: 2400/15000 done | 380 min | ETA 33.2 h`. If the ETA is far longer than you can wait, you
can skip the optional ESM baseline. The S4 prediction itself is needed for every result.

---

## 5. Stages (`python -m rhpy_hpc.driver stages` after `source scripts/_common.sh; rhpy_activate`)

| # | Stage | Kind | Notebook cell | What it does |
|---|---|---|---|---|
| 0 | `check_inputs` | cpu | 6, K4 | links/finds the inputs, checksums, lists the chains in menv_results.json, MMseqs2 self-test |
| 1 | `load_s4` | cpu | 7 | S4 FASTA → `datasets/s4_chains.csv` |
| 2 | `prepare_s2` | net | 8 | Table S2 IDs → structures → chains → labels (4.55 / 4.75 Å classes) |
| 3 | `leakage_and_split` | cpu | 9–10 | removes S4 PDB IDs / sequences from S2; MMseqs2 30 % clusters; grouped split |
| 4 | `s4_structures` | net | 11 | S4 structures → evaluation labels (never used by inference) |
| 5 | `train_pass` | esm | 15 | ESM-2 attention features of S2 training samples (parallel CPU workers) |
| 6–9 | `fit_*` | fit | 17–22 | LightGBM baseline A, improved B/C, atom models, expected-weight smoothing |
| 10 | `validation_pass` | esm | 23 | scores of every candidate on S2 validation (parallel CPU workers) |
| 11 | `select_and_freeze` | fit | 24 | picks models + thresholds on S2 validation, freezes the bundle |
| 12 | `freeze_prob_smoothing` | fit | K6 | strip (4.55–4.75 Å) weight smoothing, chosen on S2 |
| 13 | `s2_figures` | cpu | 28 | PR curves, model bars, calibration |
| 14 | `cleanup_s2` | cpu | — | deletes S2 intermediates (§7) |
| 15 | `s4_predict` | esm | 26, K5 | sequence-only prediction of every S4 chain (parallel CPU workers) |
| 16 | `s4_manifest` | cpu | 26–27 | prediction manifest |
| 17 | `s4_evaluate` | cpu | 27 | S4 contact metrics (AP, F1, MCC, …) with PDB-bootstrap CIs |
| 18 | `s4_figures` | cpu | 28 | S4 metric bars |
| 19 | `neighbour_lists` | cpu | K7 | Files A–E (parallel parts): inner list 0–4.55 Å (weight 1), strip list 4.55–4.75 Å (smoothed weight) |
| 20 | `legacy_export` | cpu | 29–33 | optional Part-I export (off) |
| 21 | `nonredundant` | cpu | K8 | File F (parallel parts): non-redundant contact list per functional group |
| 22 | `rhpy` | cpu | K9 | File G (parallel parts): Hpy_A, BF, tHpy, rHpy per functional group |
| 23 | `actual_rhpy` | cpu | K-cells 135–136 | streams `menv_results.json` into a table (**first read of actual values**) |
| 24 | `oracle` | cpu | K10 | true-contact rHpy (diagnostic), parallel parts |
| 25 | `compare_rhpy` | cpu | **K11 (fixed)** | predicted vs actual rHpy, bounded memory |
| 26 | `rcsb_metadata` | net | — | resolution / method / class / Pfam / UniProt |
| 27 | `exp2_leakage` | cpu | — | Experiment 2 |
| 28 | `esm_embeddings` | esm | — | ESM-2 embeddings (PCA-64) for the Exp. 1 neural-network baseline |
| 29–32 | `exp1_baselines`, `exp3_ablation`, `exp4_groups`, `exp5_robustness` | cpu | — | Experiments 1, 3, 4, 5 |
| 33 | `sanity_tests` | esm | 35, K12 | sanity checks + unit tests |
| 34 | `collect_results` | cpu | 38 | fills `RESULTS/` |
| 35 | `exp6_repro` | cpu | 37 | Experiment 6 |
| 36 | `cleanup_final` | cpu | — | deletes S4 per-chain intermediates (§7) |
| 37 | `finalize` | cpu | — | refreshes `RESULTS/00_SUMMARY.md`, final disk usage |

The notebook's Part-I cell 33b (`postprocess.py`) is not run. It is superseded by the S2-fitted probabilistic strip
smoothing of stage 19, which the notebook itself marks as authoritative for rHpy.

---

## 6. The K11 memory fix
The old K11 reached ~30 GB because it:
* loaded `menv_results.json` at once;
* concatenated File G of every chain (~9 million rows with Python-string columns);
* merged the oracle table into that and copied it again.

`src/rhpy_hpc/compare_lowmem.py` now:
* **streams** the JSON protein by protein into a compact parquet table;
* compares **part by part** (500 chains at a time: only the needed File G columns, only that part's actual rows,
  aligned, oracle attached, dtypes shrunk);
* runs the unchanged scoring code once on the compact table.

Measured on 5.5 million functional groups: scoring took about 65 s and peaked at 5.5 GB RAM, instead of crashing at
30 GB. The experiments use the same compact table, vectorised features, sufficient-statistics bootstraps and capped
training samples (`max_train_rows`).

---

## 7. Disk clean-up (`config/run_config.yaml → cleanup:`)
Every deleted file is listed in `project/reports/cleanup_log.csv`.

| When | What is deleted | Last reader |
|---|---|---|
| `cleanup_s2`, right after the models **and** the strip smoothing are frozen | `esm_features/train_samples/*.npz`, `validation_results/chains/*.npz`, `pdb_ground_truth/S2/*.npz`, all downloaded structure files | fit stages, selection, strip-smoothing freeze |
| after Experiment 1 | `derived/esm_embeddings/` | Experiment 1 |
| `cleanup_final`, after every evaluation and experiment | `s4_test_results/predictions/*.npz`, `s4_neighbourlists/chains/*.parquet`, `pdb_ground_truth/S4/*.npz` | S4 evaluation, neighbour lists, oracle, sanity checks |

What stays:
* the models and all reports
* the neighbour lists and group tables of all S4 chains (parquet)
* the actual-rHpy table, the merged comparison table and the oracle parts
* `RESULTS/`

So `bash scripts/start.sh --redo-from compare_rhpy` still works after the clean-up. Plan for **200–300 GB free disk**
at the peak. The 4.55/4.75 Å cut-offs give ~25 % more neighbours than 4.25/4.45 Å, so the lists are larger.
Afterwards mostly the neighbour lists remain (see `RESULTS/logs_and_runtime/disk_usage_final.csv`). Set
`cleanup: enabled: false` to keep everything.

---

## 8. Where the results are — `RESULTS/`

| Folder / file | Content |
|---|---|
| `00_SUMMARY.md`, `00_SUMMARY.json` | **chosen models**, **thresholds**, strip-smoothing method, S2-validation and S4 scores (precision, recall, **F1**, MCC, AP, ROC-AUC, Brier, ECE), **rHpy headline** (Pearson, Spearman, R², MAE, RMSE, bias + CIs), experiment highlights |
| `01_model_selection/` | `frozen_selection.json`, `frozen_thresholds.csv`, `probabilistic_smoothing.json`, `fit_report.json`, `leakage_audit.json`, `s2_validation/*.csv` (every candidate's metrics), `s2_validation_strip_smoothing/` |
| `02_contact_prediction_S4/` | `s4_metrics_by_stratum.csv`, `s4_bootstrap_ci.csv`, per-chain metrics, `s4_evaluation_summary.json` |
| `03_neighbour_lists/` | `ALL_chains_group_rhpy_predicted.parquet` (File G of every chain), readable CSV examples of the inner (0–4.55 Å) / strip (4.55–4.75 Å) / weighted / atom-wise / per-group lists for 25 chains, `WHERE_THE_FULL_LISTS_ARE.csv` |
| `04_rhpy_comparison/` | `overall.csv`, `by_group_type.csv`, `by_residue_and_group.csv`, `by_predicted_rsa.csv`, `per_chain.csv`, `other_targets.csv`, `SCORE_SUMMARY.json`, `merged_predicted_vs_actual.parquet` |
| `exp1_baselines/` … `exp6_reproducibility/` | the paper experiments (§9), each with its own `README.md` |
| `figures/` | every figure (PNG + PDF) |
| `logs_and_runtime/` | `stages.json`, `hpc_runtime.csv` (minutes + peak RAM per stage), sanity checks, unit tests, clean-up log, disk use, pipeline logs |

---

## 9. The paper experiments
All metrics use **PDB-entry bootstrap 95 % CIs** (functional groups are nested in chains and PDB entries), and
paired comparisons use the same bootstrap draws for both methods.

**Experiment 1 — baselines.** Every method is scored on the same functional groups:
* rHpy = 1
* global mean, amino-acid mean, group-type mean, (amino acid, group) mean
* Random Forest and XGBoost on sequence features
* Random Forest + predicted RSA
* an MLP on a one-hot sequence window
* an MLP on ESM-2 embeddings
* the pipeline

Learned baselines use 5-fold CV grouped by PDB entry and 30 % identity cluster. They see actual rHpy of other
proteins; the pipeline uses no rHpy labels at all.

**Experiment 2 — leakage** (`leakage_checks.csv`, each check PASS / WARN / FAIL / MANUAL):
* the same PDB entries in S2 and S4
* identical sequences under other PDB IDs
* near-duplicates
* the same UniProt accession
* the maximum identity of every S4 chain to S2 (MMseqs2)
* how the S2 split was built
* no target-derived information, with timestamps
* the **identity-controlled evaluation** (< 30 % identity to training), to report next to the overall number

One item is `MANUAL`: confirm that the RSA predictor behind `rsa_predictions_raw.json` was not trained on these S4
proteins.

**Experiment 3 — ablation.** Three families:
* label-free physics ablations: sequence only / + predicted neighbours / + predicted burial / full;
* learned ablations;
* clearly labelled **ORACLE diagnostics**: predicted contacts + actual BF; true contacts + predicted / actual BF.

**Experiment 4 — functional groups** (`TABLE_pipeline_by_group_type.csv`). Per group type: n (groups / chains /
PDB entries), Pearson, Spearman, MAE, RMSE, bias, each with a 95 % CI, for every method, plus paired per-group tests.

**Experiment 5 — robustness**:
* effective sample size
* PDB-, cluster- and chain-level bootstrap
* chain-level metrics
* strata by length, identity, resolution, method, class, Pfam, predicted RSA
* identity-sensitivity curve
* leave-one-PDB-out jackknife
* CI width vs number of proteins

**Experiment 6 — reproducibility**:
* source code, model checkpoints, configs (incl. run signature, cut-offs, parallel settings)
* dataset tables
* environment (pip freeze, CPU, RAM)
* SHA-256 checksums
* `REPRODUCE.md`

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `status.sh` shows a FAILED stage | read `project/state/FAILED` (traceback) and `logs/run_latest.log`; fix; `bash scripts/start.sh` |
| "missing input file(s)" | put the 4 files in `raghav_rhpy/inputs/` (§1) |
| "structure files are not downloaded yet and RCSB is not reachable" | check the internet connection (or `bash scripts/prefetch.sh`), then `bash scripts/start.sh` |
| "MMseqs2 is required … could not be run" | re-run `bash scripts/setup_env.sh` (as a last resort `MMSEQS_REQUIRED: false`; Experiment 2 then WARNs) |
| log says "a worker process died (probably out of memory)" | nothing to do (it continues with fewer workers); to avoid it set `esm_workers` / `max_long_jobs` lower |
| run keeps crashing ("crashed N times") | lower `parallel: esm_workers` and `threads_per_esm_worker`, close other programs, `bash scripts/start.sh` |
| machine too slow to use while running | `parallel: cpus: 14` (leave cores free) and/or `NICE_LEVEL=19`, then `stop.sh` + `start.sh` |
| `conda activate` fails | set `CONDA_SH` in `scripts/settings.sh`, or `ENV_KIND=venv` and re-run `setup_env.sh` |
| "already running" | it is: `bash scripts/status.sh`; to restart: `bash scripts/stop.sh` then `bash scripts/start.sh` |
| "another job is running this project" after a hard power-off | delete `project/state/RUNNING.lock` and `project/state/runner.pid`, then `bash scripts/start.sh` |
| "cut-off mismatch" | `R_INNER`/`R_OUTER` in `config/run_config.yaml` and `src/rhpy_seq/switching.py` must be equal |
| want to recompute something | `bash scripts/start.sh --redo-from <stage>` |
| "S4 per-chain prediction files were already cleaned up" | re-run only from `compare_rhpy` onward, or delete `project/state/CLEANED_s4.json` and redo from `s4_predict` |
| start completely over | `bash scripts/stop.sh`, delete `project/` and `RESULTS/` (keep `inputs/`), `bash scripts/start.sh` |

The original method documentation of the notebook is in `docs/`, updated to the 4.55 / 4.75 Å cut-offs.
