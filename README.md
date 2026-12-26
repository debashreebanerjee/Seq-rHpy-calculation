# Seq-rHpy-calculation

Computing the MENV microenvironment hydrophobicity descriptor **rHpy1** for every
functional group of a protein **from its sequence alone**, without an experimental or
predicted three-dimensional structure.

The MENV method (Bandyopadhyay & Mehler, *Proteins* **72**, 646–659, 2008) describes
the surroundings of each chemical functional group of a protein using the heavy atoms
that lie within a short distance of the group and the extent to which the group is
buried. It needs a structure. This repository replaces the structural step: attention
maps of the frozen protein language model **ESM-2** are used to predict which pairs of
heavy atoms fall inside the first contact shell (≤ 4.55 Å, plus a thin 4.55–4.75 Å
shell), and the predicted neighbour lists are combined with a sequence-based buried
fraction and the published MENV constants.

On an independent set of 14,902 protein chains the predicted rHpy1 values agree with
the values computed by the MENV program from experimental structures with a Pearson
correlation of **0.52** and a mean absolute error of **0.18** over **12,279,608**
functional groups, with no loss of accuracy for chains below 30 % sequence identity to
the training data. The contact model itself is scored on the 14,823 of these
chains that carry usable structure-derived contact labels; `docs/README.md`
explains the three chain counts (14,917 predicted, 14,902 with reference rHpy1
values, 14,823 with contact labels).

Documentation in `docs/` was written against the original working layout; `docs/PATH_MAP.md`
resolves every file name it uses to its path here.

## Headline results

| Quantity | Result |
| --- | --- |
| Residue pairs within 4.55 Å | average precision 0.827, precision 0.828, recall 0.716 |
| Heavy-atom pairs within 4.55 Å | average precision 0.700, precision 0.796, recall 0.577 |
| Buried fraction of a group | Pearson r 0.53, MAE 0.175 |
| **rHpy1, sequence only** | **Pearson r 0.523, MAE 0.183, bias +0.036** |
| rHpy1 with structure-derived burial | Pearson r 0.747, MAE 0.122 |
| rHpy1 with structure-derived contacts | Pearson r 0.708, MAE 0.153 |
| rHpy1 with both from structure | Pearson r 0.925, MAE 0.061 |
| rHpy1 = 1 for every group (trivial) | MAE 0.578 |

Every number above is reproduced by the files under `results/`.

## What is in this repository

```
esm_final.ipynb        Original ESM-2 contact-prediction notebook (unchanged)
                       (already in the repository; this upload does not touch it)
src/rhpy_seq/          The pipeline: ESM-2 features, contact models, neighbour lists,
                       MENV tables, rHpy computation, evaluation
src/rhpy_hpc/          Driver for running the whole pipeline on one machine, plus the
                       six analyses reported in the manuscript
config/                run_config.yaml (full run) and smoke_config.yaml (tiny test run)
scripts/               Shell wrappers: setup_env.sh, start.sh, status.sh, stop.sh,
                       smoke_test.sh
env/                   requirements.txt and environment.yml
tests/                 Unit tests and a synthetic end-to-end smoke test
docs/                  Notes on the dataset, leakage control, post-processing and the
                       shell-weighting method
results/               Summary tables behind every figure and number (small CSV/JSON
                       files only; no bulk predictions)
paper/figures/         Figures of the manuscript (PNG and PDF)
paper/make_figures.py  Rebuilds those figures from results/
```

`esm_final.ipynb` is the original notebook and is kept exactly as it was. It is
already present in the repository and is not part of this upload, so it is never
overwritten, moved or reformatted. Nothing in
this repository modifies it, and the pipeline in `src/` does not import from it.

## Requirements

Python 3.11, CPU only; no GPU is required. Main dependencies: `torch`,
`fair-esm`, `lightgbm`, `scikit-learn`, `numpy`, `pandas`, `pyarrow`, `biopython`.
MMseqs2 is needed for the sequence-identity clustering used in dataset splitting and
leakage checks.

```bash
git clone https://github.com/debashreebanerjee/Seq-rHpy-calculation.git
cd Seq-rHpy-calculation
bash scripts/setup_env.sh        # conda env, or a venv if conda is absent
```

or, in an environment you manage yourself:

```bash
pip install -r env/requirements.txt
```

## Running the pipeline

Place the four input files in `inputs/` (see `inputs/PUT_YOUR_4_INPUT_FILES_HERE.txt`
for the exact names), then:

```bash
bash scripts/smoke_test.sh       # ~minutes: checks the installation end to end
bash scripts/start.sh            # the full run, in the background
bash scripts/status.sh           # progress
bash scripts/stop.sh             # stop it
```

The run writes to `project/` while it works and copies every table and figure into
`RESULTS/`. Settings that affect the science (cut-off radii, seed, switching function)
are in `config/run_config.yaml`; settings that depend on the machine (number of CPUs,
conda or venv) are in `scripts/settings.sh`.

To rebuild the figures of the manuscript from a completed run:

```bash
python paper/make_figures.py RESULTS EXPERIMENTS paper/figures
```

## Outputs

For each chain the pipeline writes the predicted inner (≤ 4.55 Å) and outer-shell
(4.55–4.75 Å) neighbour lists, the non-redundant environment of every functional group,
the predicted buried fraction, and the predicted Hpy_A, tHpy and rHpy1 values. The
schema of each output file is described in `docs/`.

Bulk prediction files are not kept in this repository. They are deposited separately;
see the data availability statement of the manuscript.

## Credentials

No credential, token or key is stored in this repository. `src/rhpy_seq/kaggle_drive.py`
reads an rclone configuration from the Kaggle secrets store at run time when the
pipeline is run on Kaggle; it never writes one to disk inside the repository. Do not
commit `inputs/`, `project/` or any configuration that contains a token — `.gitignore`
already excludes them.

## Data

The reference values, predicted solvent accessibilities, dataset sequences and the
summary tables behind every figure are deposited at Zenodo:
https://doi.org/10.5281/zenodo.25655413 (CC BY 4.0). They are not in this repository;
see `inputs/PUT_YOUR_4_INPUT_FILES_HERE.txt`.

## Licence

MIT, see [LICENSE](LICENSE). All code here was written for this project; no third-party
source is included. The dependencies are used through their public interfaces and keep
their own licences (fair-esm MIT, LightGBM MIT, PyTorch BSD-3-Clause, XGBoost
Apache-2.0, Biopython BSD-style). MMseqs2 is GPL-3.0; it is not redistributed here, but
downloaded during setup and run as a separate program, so its terms apply to that
binary and not to this code. The MENV reference data and the original Fortran
implementation belong to their authors.

The Zenodo deposit of the sequences and result tables is released under Creative
Commons Attribution 4.0 (CC BY 4.0), which is a data licence rather than a software one.

## Project team

- Raghav Gulati
- Abhishek Mishra
- Aditya Kumar

Design Project BIO F376, Department of Biological Sciences, Birla Institute of
Technology and Science, Pilani, Hyderabad Campus.

## Acknowledgement

We thank **Prof. Debashree Bandyopadhyay** for supervising this work, for access to the
MENV method and its reference data, and for her guidance throughout the project.

## Citation

If you use this code, please cite:

```
[Authors]. Computing the microenvironment hydrophobicity descriptor rHpy1 from protein
sequence using a protein language model. [Journal], [Year]. [DOI]
```

and the method it builds on:

```
Bandyopadhyay, D., & Mehler, E. L. (2008). Quantitative expression of protein
heterogeneity: Response of amino acid side chains to their local environment.
Proteins: Structure, Function, and Bioinformatics, 72(2), 646-659.
https://doi.org/10.1002/prot.21958
```
