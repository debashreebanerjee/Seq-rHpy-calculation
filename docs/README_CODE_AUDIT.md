# Code audit: original notebook vs. the expanded scripts

**Audited files:**

* `esm-final.ipynb`: 21 cells, saved outputs inspected.
* `selected_scripts.zip`: 15 scripts, 5,415 lines.
* `atom_neighbourhood_scripts.zip`: 7 scripts. 2 are identical copies of `selected_scripts`
  files (12, 11B-resume), 3 differ in small ways from their `selected_scripts` versions (08, 10, 10B),
  and 2 are only here (11B, 11B-optimized).
* `MENV_Calculation_Draft(1).docx`, `MidSem_Report_RaghavGulati_2023B1A70996H (4).docx`,
  `manuscript-r0 (1).pdf`, the ACS Omega paper, and the 2008 Proteins paper.

**What was executed:**

* Nothing from the ZIPs was executed. They depend on a missing `config.py` and on CSVs that were
  not supplied.
* Statements below come from reading the code and the saved notebook outputs.
* No performance number of the expanded pipeline was supplied, so none is quoted.

## 1. The original notebook (`esm-final.ipynb`): what it actually did

| Item | Evidence (cell) |
|---|---|
| Data | 732 PDB IDs from `pdb_codes.csv` (Kaggle; **file not supplied**) → 1,333 protein chains (cell 5 output) |
| Sequence | observed standard residues with ≥1 heavy atom, concatenated (gaps removed); HETATM flag ignored; MSE dropped |
| Labels | residue pair = contact if **any** non-H atom pair ≤ 4.55 Å (`cKDTree.query_pairs(r=4.55)`); only i = j removed (cells 0, 7) |
| Features | fair-esm `esm2_t33_650M_UR50D`; `attentions[0][..., 1:-1, 1:-1]`; per (layer, head) `apc(symmetrize(A))`; 660 features, layer-major; pairs `np.triu_indices(L, 1)` (cell 9) |
| Split | `GroupShuffleSplit` by PDB ID, 70/15/15: train 926 chains / 512 PDBs / 18,138,125 pairs; val 220 / 110 / 3,983,291; test 187 / 110 / 3,608,263 (prevalence 3.79 %) (cell 10) |
| Training data | per-chain quota 161 rows; 5:1 neg:pos → 146,631 rows, 23,774 positives (16.2 %) (cell 11) |
| Models | Decision Tree, RF, XGBoost, **LightGBM** (250 trees, 31 leaves, lr 0.05, `scale_pos_weight` = neg/pos), MLP (cell 12) |
| Selection | validation AP (LightGBM 0.844); F1-optimal validation threshold 0.9153, frozen (cells 15–16) |
| Test (once) | AP 0.832, ROC-AUC 0.979, P 0.807, R 0.718, **F1 0.760** (cell 17) |

**Strengths, all retained:**

* PDB-grouped split
* threshold frozen on validation
* exhaustive validation and test at natural prevalence
* AP as the primary metric
* memory-bounded per-chain on-the-fly features

**Issues found:**

1. **Hidden-state dependency.** Cell 5 calls `download_pdb`, but that function is defined in
   cell 7. The notebook only worked because cells were run out of order. Cell 5 also downloads to
   `./pdb_files`, while later cells use `BASE_DIR/pdb_files`.
2. **Double class balancing.** The 5:1 sample (16 % positives) is fitted with
   `scale_pos_weight ≈ 5.17` on top, so the effective training prior is about 50 %. The
   probabilities are therefore strongly inflated, which is why the F1-optimal threshold is 0.915.
   No calibration was done. This is not a bug for ranking (AP), but such probabilities cannot be
   used as probabilities, for example in expected weights.
3. **`subsample=0.8` is inert.** LightGBM ignores it unless `subsample_freq > 0`. It is kept
   verbatim in Baseline A so the baseline stays faithful.
4. **Easy positives.** Pairs with i,i+1 are always in contact (peptide bond), and many
   i,i+2…i+4 pairs are too. They are counted in AP and F1. This is legitimate for MENV, which needs
   neighbours, but it inflates the score relative to standard contact benchmarks. The new pipeline
   adds separation-stratified metrics (1, 2–5, 6–11, 12–23, ≥24).
5. **No homology-aware grouping.** The split groups by PDB ID only.
6. **Not the S2/S4 benchmark.** Of the 732 IDs, 92 are in Table S2, 2 in Table S4, and 1 in the S4
   FASTA. The 2008 paper used 733 proteins; whether the 732 IDs are that set cannot be verified from
   the supplied files. **The 0.760 F1 therefore cannot be expected on S4.**

## 2. The expanded pipeline (`selected_scripts`, `atom_neighbourhood_scripts`)

| Script | Purpose | Assessment |
|---|---|---|
| 01_prepare_datasets | remove S4 rows whose PDB IDs are in S2 | sound; needs missing `config.py` and missing `allproteins_s2/s4.csv` |
| 02_validate_deduplicate | validate; exact dedup within sets; remove S4 sequences identical to S2 | sound. The supplied S4 FASTA is consistent with this output: 0 PDB overlap with Table S2, while the 64 Table S4 IDs that overlap Table S2 are absent. No similarity clustering |
| 03_create_train_validation_split | greedy PDB-grouped 80/20 | sound, but downstream scripts read a **different** folder (`structure_filtered/`) that no supplied script writes |
| 04_download_pdb | parallel PDB downloads | PDB format only; no mmCIF fallback, so large entries fail |
| 05_validate_pdb_chains | unique-alignment mapping, canonical atom inventory | sound and conservative; reused in spirit (`labels.align_reference_to_observed`) |
| 06_generate_atom_contacts | atom pairs ≤ 4.55 Å per chain | correct, but **no 4.75 Å / transition labels exist anywhere** |
| 07_extract_esm2_features | HF `EsmModel` attentions → sym + APC, float16 | equivalent maths, not bit-identical to fair-esm; chains > 1022 dropped (no windowing) |
| 08_prepare_atom_training_data | 792-feature atom samples, positives vs **uniform** negatives 1:5 | see bugs B2, B5; the two copies of the script differ (B1) |
| 09_audit_atom_training_smoke | independent label/feature audit | good practice; mirrored by `sanity.py` |
| 10_train_atom_models | DT/RF/XGB/LGBM/AdaBoost/MLP on 792 features | the MLP has **no feature scaling** (the original used `StandardScaler`) |
| 10B / 10C | sample-based validation at natural prevalence; comparison plots | sound; 10C explicitly writes **no** `selected_model.json` |
| 11_external_test_atom_models | sample-based S4 test with a frozen threshold | requires a `selected_model.json` with keys no script writes; `selected_model == 'mlp'` is **hard-coded** |
| 11B (three variants) | exhaustive S4 atom-pair inference | bugs B1, B3, B4 |
| 12_generate_S4_neighbourhood_tables | per-chain edge and atom tables | depends on the S4 contact files, i.e. on the S4 structures |

### Bugs and defects (fixed in the new pipeline, not patched in the old scripts)

* **B1: inconsistent cutoff checks.**
  * `11B_predict_all_S4_atom_contacts.py` (line 138, only in `atom_neighbourhood_scripts`; the two
    "optimized" variants import and run it) raises `Wrong structural cutoff` unless
    `abs(threshold_angstrom − 4.75) ≤ 1e-5`.
  * Step 06 writes `THRESHOLD = 4.55`, so **every S4 chain fails** with the supplied scripts.
  * In addition, `atom_neighbourhood_scripts/src/08` (line 264) checks `!= np.float32(4.75)`, while
    `selected_scripts/src/08` (line 272) checks `4.55`. The two copies disagree.
  * **Fix:** one label source with both bounds (≤ 4.55 inner, (4.55, 4.75] transition), stored
    distances, and a single configuration signature.
* **B2: `NameError`.** Line 231 of `selected_scripts/src/08` (line 223 of the other copy) reads `args.allow-incomplete`, which Python parses as
  `args.allow - incomplete`. The script crashes as soon as any chain is missing.
* **B3: structure dependence at inference.** 11B takes the atom inventory (`sequence_index`,
  `residue_aa`, `atom_name`) from the **S4 contact files**, which are built from the S4 PDB
  coordinates. Only experimentally observed atoms and residues are scored, and inference cannot run
  without the S4 structures.
  * **Fix:** `chemistry.build_chain_atom_table(sequence)`. `predict.py` imports no structure code,
    which is checked statically and by running inference with the structure parser disabled.
* **B4: excessive computation.** 11B scores **every** inter-residue atom pair with 792 features.
  That is O(N_atoms²) per chain, about 2.7 × 10¹⁰ pairs over S4.
  * **Fix:** hierarchical residue → atom scoring with a candidate filter whose recall is set on S2
    (default 0.99) and reported on validation. An unfiltered comparator runs on small validation
    chains.
* **B5: calibration and prevalence mismatch.** Positives are trained against uniform negatives at
  1:5 (16.7 % prior), while the natural atom-pair prevalence is roughly 0.2–0.6 %. Uniform negatives
  are mostly trivially distant pairs, so hard negatives (atoms inside contacting residues) are rare
  in training. Thresholds were tuned on sample-based validation (correct), but the probabilities
  are not calibrated.
* **B6: missing artefacts.**
  * `config.py`
  * `allproteins_s2.csv` / `allproteins_s4.csv`
  * the script that writes `structure_filtered/`
  * `selected_model.json`
  * inside `selected_scripts.zip`, `11B_..._optimized_resume.py` loads
    `src/11B_predict_all_S4_atom_contacts.py`, which exists only in the other ZIP
  * scripts named in the MENV draft: `11A`, `step11b`, `12_train_validate_test_lightgbm.py`,
    `13_atom_pair_train_validate_balanced_v2.py`, `14_…`, `16_deduplicate_then_split_v3.py`,
    `17_external_test_atom_pair.py`
* **B7: two incompatible project roots.** `selected_scripts/08` and `06` read
  `ROOT.parent/'sequence_based_menv_445'`; 10B, 11 and `atom_neighbourhood_scripts/08` read `ROOT`.

### Why the 792-feature model may have scored lower F1 (no guessing beyond the evidence)

1. **Different task and prevalence.** Atom-pair positives are far rarer (about 0.2–0.6 %) than
   residue-pair positives (3.8 %), and F1/AP depend strongly on prevalence. Atom-level and
   residue-level F1 are **not the same benchmark**.
2. **Sampling.** Uniform negatives give the model few hard negatives, and its predictions are not
   calibrated (B5).
3. **The MENV draft itself** reports that the 660-only LightGBM "showed better scores" than the 792
   model. The 660-only result is residue-level, so the comparison mixes tasks (point 1).
4. **Unscaled MLP inputs** (the selected decoder). This is plausible but **untested**, because no
   results were supplied.

The new pipeline measures the question directly on identical S2 validation data. It compares D792c
(the 792 schema, conditional), U792 (the expanded recipe, unconditional) and the hierarchical models
in `atom_system_comparison.csv` and `unfiltered_comparator.csv`.

## 3. Retained / rejected / rewritten

| Element | Decision |
|---|---|
| fair-esm ESM-2 650M, sym + APC, 660 features, layer-major, triu order | **retained verbatim**; unit test proves identity to the original per-head loop |
| original LightGBM recipe and sampler | **retained** as Baseline A (only the RNG is per chain, so it can resume); same recipe for 4.75 Å |
| F1-optimal threshold frozen on validation; AP primary | **retained** |
| PDB-grouped split | **retained and strengthened**: grouping also by MMseqs2 cluster; separate calibration fold |
| exact sequence dedup, S2 priority (02) | **retained**; S4 never pruned, S2 pruned instead |
| unique-alignment mapping (05) | **retained** (fast path for identical strings) |
| 792 descriptors (08) | **retained as a comparator** (D792c, U792); exact 132-descriptor encoder |
| HF transformers ESM, float16 caches | **rejected** (not bit-identical to the baseline features) |
| PDB-only downloads | **rewritten** with an mmCIF fallback |
| 4.55-only labels | **rewritten**: inner, transition and distances |
| atom inventory from S4 structures | **rejected**: sequence-derived canonical atoms |
| exhaustive 792-feature atom scoring of S4 | **rejected**: hierarchical with a measured filter recall |
| uncalibrated 1:5 probabilities | **rewritten**: π-weighted samples, isotonic calibration, coherent cumulative probabilities |
| hard-coded MLP selection, hand-written `selected_model.json` | **rejected**: automatic selection on S2 validation, hashed frozen bundle |
| two independent cutoff classifiers subtracted | **rejected**: hierarchical product, multiclass or coherent cumulative models; negative strips impossible |
