# Sequence-only atom microenvironments for rHpy1 — S2 → S4

BITS Pilani, Hyderabad Campus · BIO F376 project under Prof. Debashree Bandyopadhyay

This package predicts, **from the amino-acid sequence alone**, which heavy-atom pairs of a protein
chain fall in

* the **inner region**, d ≤ 4.55 Å, and
* the **transition region**, 4.55 < d ≤ 4.75 Å.

It also gives a **predicted expected switching weight** E[w(D) | sequence] for every retained atom
pair. This weight removes the hard 4.55 Å discontinuity in the rHpy1 microenvironment calculation.
Structures are used **only** to build training labels (S2) and to score predictions (S2 validation,
S4 external test). They are never inference inputs.

> **Status of results.** No numbers in this repository are claimed as scientific results. The
> package was only run locally as a plumbing test: real PDB files from the Biopython test suite and
> a **randomly initialised** ESM-2 (the real 33 × 20 architecture), because RCSB and the ESM weights
> were unreachable from the build environment. All S2-validation and S4-test metrics come from
> running the notebook in Google Colab, as described below.

---

## 1. Project objective

The laboratory's rHpy1 needs a 3-D structure, because the microenvironment of each functional group
is built from the atoms in its first contact shell. This project replaces that structure with
sequence-derived predictions:

```
sequence ─► ESM-2 esm2_t33_650M_UR50D attention (33 layers × 20 heads = 660 sym+APC features / residue pair)
         ─► calibrated residue-pair cumulative probabilities  P(d≤4.55), P(d≤4.75)          [model R*]
         ─► candidate residue pairs  (P(d≤4.75) ≥ τ_cand, τ chosen for 99 % recall on S2)
         ─► canonical heavy atoms generated from sequence (no structure inventory)
         ─► conditional atom-pair model q(class | residue contact, atom identities, ESM PCs)  [model D*]
         ─► coherent p_inner, p_transition, p_outside  (sum to 1; nested; no negative strip)
         ─► expected switching weight E[w]  (Method A–D, chosen on S2 validation)            [method S*]
         ─► neighbour lists A–F  ─►  rHpy1 interface (rhpy_interface.py)
```

## 2. Data preparation

| Set | Source | Use |
|---|---|---|
| **S2** | 7,188 PDB IDs extracted from *Table S2* of `MENV_Calculation_Draft(1).docx` (no S2 FASTA/CSV was supplied; Cell 6 still searches for one). Structures downloaded from RCSB (PDB format, mmCIF fallback). | training, calibration, ALL selection |
| **S4** | `s4_deduplicated.fasta`: 14,917 chain records from 7,926 PDB entries (18 chains > 1022 residues, 4 chains < 2 residues, all canonical letters) | frozen external test; every record is predicted |

S2 chain sequences are the **observed** standard residues of each chain. MSE is mapped to MET.
Other modified residues are excluded and audited. This matches the original notebook, and the S4
FASTA appears to use the same convention: for example, `12CA_A` starts at Trp5. Cell 12 verifies
this convention per chain.

Leakage control (Cell 9) works as follows. Details are in `README_DATASET_AND_LEAKAGE.md`.

* S2 chains are removed when their PDB ID or exact sequence occurs in S4. S4 itself is never pruned.
* Exact duplicate sequences within S2 are removed, because homo-oligomer copies would otherwise
  dominate training.
* S2 chains longer than 1022 residues are not used for training, because they cannot be encoded
  without windowing.
* MMseqs2 clustering is applied at 30 % identity and 50 % coverage. The split then uses union-find
  groups of {PDB ID, sequence cluster}: fit ≈ 70 %, calibration ≈ 10 %, validation ≈ 20 %. Any PDB or
  exact-sequence overlap between parts aborts the run.
* Each S4 chain is annotated with its best identity to S2. S4 metrics are reported by identity bin,
  and this annotation is never used for fitting.

## 3. Model architecture

Selection uses the S2 validation split only, with the rule "simplest candidate that is not
significantly worse than the best", using a paired, PDB-grouped bootstrap.

**Residue level (660 features, identical ordering to the original):**

| | model | notes |
|---|---|---|
| A | **Baseline A**: original LightGBM (250 trees, 31 leaves, lr 0.05, `scale_pos_weight` on a 5:1 sample of ≤150 k rows, exact original sampler) | preserved verbatim; same recipe at 4.75 Å for the cumulative pair |
| B | 660-feature LightGBM pair with π-weighted stratified sampling, class re-weighting chosen on the S2 calibration fold, early stopping, isotonic calibration | "improved weighting/sampling/calibration/hyper-parameters" |
| C | 3-class (outside / inner / transition) LightGBM; coherent by construction; calibrated cumulatively | "modest multitask/ordinal" |

**Atom level (conditional on the residue pair having min d ≤ 4.75 Å):**

| | model | features |
|---|---|---|
| D0 | copy the residue probability to every atom pair (the invalid shortcut, kept as a comparator) | — |
| D1 | 3-class LightGBM | atom identity (167 residue-specific atom codes) + element + backbone + sequence-separation bin |
| D2 | D1 + 32 PCs of the 660 ESM features | |
| D2cum | two cumulative binaries with D2 features | |
| D792c | the expanded **792 schema** (660 + 132 one-hot), conditional | |
| U792 | the expanded pipeline's **unconditional** 792 model (positives vs uniform negatives, 1:5) | scored exhaustively on small validation chains (the unfiltered comparator) |

The final atom probabilities follow the chain rule exactly:
`P(d_atom≤4.55|x) = P(d_res≤4.75|x)·q25(x)` and `P(d_atom≤4.75|x) = P(d_res≤4.75|x)·q45(x)`.

## 4. Training, validation, S4 testing

* **Fit fold:** all model fitting.
* **Calibration fold:** early stopping, B's hyper-parameter and weighting choice, isotonic
  calibration, and τ_cand.
* **Validation split:** model-family selection, smoothing-method selection, and every
  classification threshold (F1-optimal at natural prevalence). Metrics use exact accounting: atom
  pairs outside the candidate set enter as weighted zero-score blocks.
* **Freeze:** `models/final/frozen_bundle.joblib` and `frozen_selection.json` (with hash and
  `s4_used_for_any_decision: false`).
* **S4:** prediction first (sequence only), then evaluation against S4 structures. Metrics are
  reported overall, by similarity-to-S2 bin, and by length (≤1022 vs windowed), with PDB-grouped
  bootstrap CIs. Pooled AP uses 4096-bin mergeable histograms. The difference from exact AP is
  measured on a subset of chains (`s4_histogram_vs_exact_ap_check.csv`; < 1e-4 in the local test).

Atom-level metrics are also reported by residue sequence separation
(`validation_results/atom_by_separation.csv`). In the offline plumbing run, with random ESM weights,
all atom-level skill came from |i−j| ≤ 5 (AP ≈ 0.89 at |i−j| = 1 and AP at prevalence for |i−j| ≥ 6).
Those local contacts are fixed by covalent geometry, so pooled atom AP must always be read alongside
this table.

**Benchmarks are not interchangeable.** The original 0.760 F1 is a *residue-pair* score on a
different dataset (732 PDB IDs, of which only 92 are in S2 and 1 is in the S4 FASTA). It includes
the always-positive i,i+1 pairs. Residue-level and atom-level F1 are never compared. Separation-
stratified residue metrics are reported as well.

## 5. Running it in Google Colab

1. Open `notebook/Sequence_Only_rHpy1_S2_to_S4.ipynb` in Colab and select a **GPU (T4 or better)**
   runtime.
2. Upload at least `s4_deduplicated.fasta` and `MENV_Calculation_Draft(1).docx`. Use either the
   Colab Files panel (`/content`) or `MyDrive/Sequence_Only_rHpy1_S2_to_S4/inputs/`. The other
   attachments are optional and are only inventoried.
3. Run Cells 1 → 38 in order. Cell 3 asks for Drive authorisation. Cell 4 holds the only settings:
   keep `RUN_MODE="smoke"` for the first run (about 60 S2 entries, 20 S4 chains predicted and
   evaluated; every S4 record still gets a manifest row).
4. For the real experiment, set `RUN_MODE="full"`. The defaults cap validation at 800 chains for
   residue-level selection and 150 chains for atom-level selection; change these through
   `CONFIG_OVERRIDES`.

**Resume after a disconnection.** Re-run Cells 2 → 4c, then re-run the interrupted cell. Every stage
is checkpointed per entry or chain on Drive and keyed by a configuration signature (`RUN_SIGNATURE`)
and, for predictions, by the model-bundle hash. Outputs from different model versions are therefore
never mixed. To force recomputation, set `OVERWRITE=True` in `CONFIG_OVERRIDES`.

**Rough full-run requirements.** These are printed by Cell 7 and refined from measured chains in
Cell 26:

* about 1 h of ESM for S4 on a T4, about 1 h of LightGBM residue scoring, and about 1–2 h of export
* about 2–4 h for S2 download, labels and training (dominated by 7,188 downloads and the ESM pass)
* **about 30 GB on Drive** with csv.gz + parquet exports, or about 15 GB with
  `EXPORT_CSV_PARTS=False` (parquet only)

## 6. Output directory (`MyDrive/Sequence_Only_rHpy1_S2_to_S4/`)

```
inputs/              copies of the attachments (never modified)
datasets/            s2_chain_audit.csv, s2_split.csv, s2_removed_chains.csv, s4_chains.csv,
                     s4_similarity_to_s2.csv, leakage_audit.json
pdb_ground_truth/    structures/, S2/ S4/ per-chain label .npz (LABELS ONLY), *_status/ checkpoints
esm_features/        train_samples/ per-chain shards (never full L×L×660 tensors)
models/              candidates/ (A,B,C, D1,D2,D2cum,D792c,U792, smoothing, PCA, prior), final/ (frozen)
validation_results/  per-chain score files + all comparison tables
s4_test_results/     predictions/ (residue arrays per chain), prediction_manifest.csv, S4 metrics
s4_neighbourlists/   chains/ (per-chain parquet), *_parts/ (sharded csv.gz + parquet), INDEX, SCHEMA.md,
                     S4_prediction_coverage.csv (File F), combined CSVs when < COMBINED_CSV_MAX_GB
figures/ reports/ logs/ checkpoints/ src/ tests/ final_package/ (ZIPs)
```

## 7. Neighbour-list format

`s4_neighbourlists/SCHEMA.md` is written with every export.

| File | Content |
|---|---|
| A `S4_neighbours_0_to_4p55` | atom pairs predicted inner (p_inner ≥ t_inner) |
| B `S4_neighbours_4p55_to_4p75` | atom pairs predicted transition (not inner and p_transition ≥ t_transition); disjoint from A |
| C `S4_weighted_neighbours` | every retained pair (P(d ≤ 4.75) ≥ `STORE_MIN_PROB` = 0.01) with p_inner, p_transition, p_outside, p_le_4p75 and `expected_switch_weight` |
| D `S4_atomwise_neighbourlist` | one row per canonical atom (including atoms with zero neighbours), with symmetric neighbour lists, regions, probabilities, weights and Σ E[w] |
| E `S4_residue_contact_predictions` | residue pairs with P(d ≤ 4.75) ≥ 0.01 (plus all i,i+1), selected-model and Baseline-A probabilities; complete arrays in `s4_test_results/predictions/*.npz` |
| F `S4_prediction_coverage` | one row per S4 FASTA record: status, length, atoms, pairs covered/uncovered, candidates, stored pairs, predicted counts, output paths, warnings, exclusions, evaluation status |

Identifiers are stable. `atom_uid = chain|pos1|ATOM` and `pair_id = chain|pos_i:ATOM_i|pos_j:ATOM_j`,
with i < j. Every row carries `prediction_source = sequence_only_model`, `interaction_scope =
intrachain`, and the bundle hash. PDB residue numbers and insertion codes are joined from the
evaluation mapping as annotations where available.

## 8. How the outputs feed rHpy1

`rhpy_interface.hpy_from_neighbours()` implements Eqs. 1–3 of Bandyopadhyay & Mehler (2008) on
File C rows:

* environment atoms of the same functional-group instance are excluded (B ≠ A);
* Σ_b F_b · agg_a(E[w_ab]);
* tHpy = f·HpyP + (1 − f)·HpyS;
* rHpy = tHpy/HpyS.

`agg` is one of three choices. **The expectation of a max is not the max of expectations.**

* `max_expected`: a lower bound.
* `independent_expected_max`: exact only under independence.
* `sum_upper_bound`: an upper bound.

All three are measured against structure on S2 validation (provisional groups, unit F_b):
`validation_results/group_aggregation_provisional_groups.csv`.

**Missing inputs (not fabricated).** `compute_sequence_rhpy()` refuses to run until these are
supplied (templates are written by Cell 38):

* functional-group atom definitions (2008 Supplementary Fig. S1)
* Rekker constants
* Hpy_S (Supplementary Table SII)
* buried fractions

## 9. Scientific limitations

* **Intrachain only.** ESM attention is computed per chain, so interchain contacts are **not
  predicted**. Their structural counts are reported so the gap is visible.
* **Fixed switching interval.** The paper uses r_m = r_vdW(a) + 2.275 Å and r_e = r_m + 0.2 Å.
  The interval used here is an adaptation.
* **Not C².** The Eq. 2 cubic is C¹ but not C², contrary to the requested property. The quintic
  alternative is optional and is not the paper's function (`README_SMOOTHING_METHOD.md`).
* **Expected weights are statistical, not geometric.** They are not smooth functions of a physical
  distance.
* **Atom inventory and chemistry.** Heavy atoms only: no hydrogens, and no OXT. Termini, protonation
  states, disulfides (SG–SG is predicted as an ordinary pair) and modified residues (sequence letter
  only; MSE → MET for labels) are approximations. Non-canonical letters get no atoms.
* **Missing atoms and residues.** Training and evaluation labels exist only for atoms observed in the
  structures. Predictions are still made for every canonical atom.
* **Long chains.** Chains longer than 1022 residues are windowed (W = 1022, stride 511, one owning
  window per pair). Pairs farther apart than the windows cover receive no prediction; this is listed
  in File F and reported separately.
* **Intra-residue pairs.** These come from an S2 residue-type prior (sequence-only) and do not depend
  on rotamer context.

## 10. Files

* `notebook/Sequence_Only_rHpy1_S2_to_S4.ipynb`: self-contained; it writes `src/` and `tests/` to
  Drive.
* `src/rhpy_seq/*.py`: the package.
* `tests/`: unit tests plus `local_end_to_end.py` (the plumbing test).
* `tools/build_notebook.py`: regenerates the notebook from `src/`.
* `README_SMOOTHING_METHOD.md`, `README_CODE_AUDIT.md`, `README_DATASET_AND_LEAKAGE.md`.
* `docs/LOCAL_TEST_REPORT.md`: what was actually executed here.
