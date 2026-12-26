# Datasets, exclusions, alignment decisions and leakage controls

Counts in **Section 1** were measured from the supplied files while building this package. Counts
marked *(run-time)* exist only after the notebook runs. They are written to the files named here and
are not reproduced in this document, so nothing is invented.

## 1. Supplied inputs (measured)

| Item | Count |
|---|---|
| Table S2 in `MENV_Calculation_Draft(1).docx` | **7,188** unique PDB IDs |
| Table S4 in the same document | **10,864** unique PDB IDs |
| PDB IDs in both tables | **64** |
| `s4_deduplicated.fasta` records | **14,917** chains, **7,926** PDB entries (all 7,926 are in Table S4; 2,938 Table-S4 entries have no FASTA record) |
| FASTA PDB IDs that are in Table S2 | **0**: the 64 shared IDs are absent from the FASTA |
| duplicate headers / duplicate sequences in the FASTA | 0 / 0 |
| FASTA chain lengths | min 1, median 215, mean 245.3, max 2,128; **18** chains > 1022; **4** chains < 2; 592 chains ≤ 10 residues |
| letters | only the 20 canonical amino acids |
| chains per entry | 4,082 entries with 1 chain, 2,275 with 2, 766 with 3, 463 with 4, … up to > 10 |
| suspicious records | e.g. `1VQL_4 'CCCC'`, `1VQN_4 'CC'`, `1VQP_4 'ACC'` from ribosome entries look like nucleotide (CCA-end) chains written in one-letter code. They are **flagged, not removed**: they are still predicted (sequence only). For evaluation, Cell 11/12 reports `chain_not_found_in_structure` (the chain has no amino-acid residues), `suspected_non_protein_polymer` or a mapping failure |
| original notebook dataset | 732 PDB IDs (`pdb_codes.csv`, not supplied): 92 in Table S2, 2 in Table S4, 1 in the S4 FASTA |

No S2 FASTA or CSV was supplied. Cell 6 searches `/content`, `inputs/` and the Drive root for one
first, and otherwise extracts Table S2 from the docx (`datasets/s2_id_recovery.json` records the
source used).

## 2. S2 preparation (Cells 7–8)

1. **Download.** Every Table S2 ID is downloaded from RCSB (`.pdb.gz`, falling back to `.cif.gz`),
   unless its PDB ID occurs in the S4 FASTA. Outcomes per entry go to
   `datasets/s2_download_status.csv` *(run-time)*: `cached_*`, `downloaded_*`, `404_*`, `error_*`.
2. **Chains.** Every chain of the **first model** with ≥ 1 standard residue becomes a record.
   * Water is skipped.
   * MSE → MET (SE → SD) is mapped and counted.
   * Other modified, non-standard, nucleotide and HETATM-flagged standard residues are excluded and
     counted (`n_modified_mapped`, `n_nonstandard`, `nonstandard_names`, `n_nucleotide`,
     `n_hetero_standard`).
   * Hydrogens, OXT and non-canonical atom names are ignored.
   * Altloc atoms use Biopython's default (highest occupancy) and are counted.
3. **Sequence.** The observed standard-residue sequence is the S2 sequence, as in the original
   notebook. SEQRES length is recorded for comparison (`seqres_length`).
4. **Labels.** Labels are written per chain to `pdb_ground_truth/S2/*.npz` and are used for labels
   only.
5. **Audit.** `datasets/s2_chain_audit.csv` *(run-time)* keeps one row per chain (or per failed
   entry) with its status: `ok`, `too_short`, `chain_not_found_in_structure`, `parse_error:*`,
   `structure_unavailable`, `label_error:*`. Failed chains are never silently dropped.

## 3. S4 processing (Cells 7, 11, 12)

* Every FASTA record is loaded, and **every record gets a row in File F** (the coverage manifest).
* **Inference uses the FASTA sequence only.**
* For **evaluation only**, structures are downloaded. The FASTA sequence is aligned to the observed
  residues of the named chain:
  * identical strings take the fast path;
  * otherwise a global alignment with free end gaps, **no substitutions**, and a **unique** optimal
    alignment is required;
  * ambiguous alignments and mismatches are excluded from evaluation and reported, never guessed.
* Statuses *(run-time)* go to `s4_test_results/s4_structure_mapping_audit.csv`.

## 4. Deduplication and leakage controls (Cells 9–10)

Applied in this order. Every removal is recorded in `datasets/s2_removed_chains.csv` with its reason;
summary counts are in `datasets/leakage_audit.json` *(run-time)*.

1. **S2 entries whose PDB ID is in the S4 FASTA are not downloaded.** The expected count is 0
   (measured above). S4 is never pruned.
2. **S2 chains whose exact sequence occurs in S4 are removed** (`exact_sequence_in_S4`).
3. **S2 chains longer than 1022 residues are removed from training** (`too_long_for_training`).
   This keeps every training feature exact (no windowing).
4. **Exact duplicate sequences within S2 are removed** (`duplicate_sequence_within_S2`). The kept
   representative is the first by (PDB ID, chain ID).
5. **Similarity clustering.** MMseqs2 `easy-cluster` is run at 30 % identity and 50 % coverage on
   S2. If MMseqs2 cannot be installed, an approximate 5-mer fallback is used and labelled as such.
6. **Grouped split.** Union-find components over {PDB ID, sequence cluster} are assigned whole to
   *validation* (≈ 20 %), *calibration* (≈ 10 %) and *fit* (≈ 70 %), with seed 42.
   * Calibration is part of the ≈ 80 % training side, but it is never used for gradient fitting.
   * `datasets/s2_split.csv` *(run-time)*.
7. **Assertions.** The run aborts on any of the following:
   * a PDB-ID overlap between fit, calibration and validation;
   * an exact-sequence overlap between those parts;
   * a PDB-ID or exact-sequence overlap between S2 and S4.

   Cluster overlaps are reported. They are 0 by construction when MMseqs2 is used.
8. **S4 similarity annotation.** MMseqs2 `easy-search` (S4 vs S2) records each S4 chain's best S2
   hit and identity in `datasets/s4_similarity_to_s2.csv`. S4 metrics are stratified by identity
   bin (< 30 %/no hit, 30–50, 50–70, 70–90, ≥ 90 %). **This annotation is never used for fitting or
   selection**, and S4 chains are not removed because of it.

## 5. External-test restrictions (how S4 stays frozen)

| Decision | Data used |
|---|---|
| model fitting (all candidates) | S2 fit fold |
| early stopping; B hyper-parameters and weighting; isotonic calibration; candidate threshold τ | S2 calibration fold |
| model-family, atom-model and smoothing-method selection; all classification thresholds | S2 validation |
| **S4** | prediction with the frozen bundle, then evaluation |

**Automatic checks (Cell 35):**

* training shards contain only S2 fit/calibration chain IDs, and no S4 PDB or chain ID;
* the frozen selection states `s4_used_for_any_decision: false`;
* predictions carry the bundle sha256;
* the inference module imports no structure code, and runs with the structure parser disabled.

## 6. Interchain contacts

* Structural interchain heavy-atom contacts are counted per entry (S2 audit, S4 mapping audit,
  S4 evaluation summary).
* The model processes every chain independently and **does not predict interchain contacts**.
  No interchain rows are written; `interaction_scope` is always `intrachain`.
* A cross-chain model would need paired-chain representations and independent validation. That was
  not attempted, because no validated interchain model is supported by the supplied data and budget.

## 7. Known limitations of the data protocol

* **Observed-residue sequences.** S2 sequences are the observed residues, and the S4 FASTA appears
  to follow the same convention. Disordered loops are therefore missing and junctions are artificial
  in both, so the "sequence-only" input implicitly carries this structure-derived trimming.
* **Large chains in S2.** S2 chains longer than 1022 residues are excluded from training. S4 chains
  longer than 1022 are windowed and reported separately.
* **Full-mode validation subset.** In full mode, validation selection uses up to 800 chains at
  residue level and up to 150 at atom level (configurable), sampled with seed 42 from the S2
  validation split.
