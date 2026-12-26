# AFTER-PREDICTION rHpy1 smoothing and neighbour-list deliverable

## What this version does

1. Train and validate contact prediction using **S2 only**. Keep the trained
   weights, frozen model selection and thresholds on Google Drive.
2. Run the frozen predictor on the S4 FASTA (all chains in **full** mode).
   Structures are not inference inputs. The original code does **not** model
   *interchain* contacts, even if several chains share a PDB ID.
3. Export two **hard** lists for predicted heavy-atom pairs:
   - **A:** `S4_neighbours_0_to_4p55_parts/`, predicted `d <= 4.55 Å`.
   - **B:** `S4_neighbours_4p55_to_4p75_parts/`, predicted `4.55 < d <= 4.75 Å`.
4. **Only after the model prediction and both exports are finished**, run
   **Cell 33b**. It adds `rhpy1_contact_weight` to each selected pair:
   - For every **A** row, `rhpy1_contact_weight = 1.0` **exactly**.
   - For every **B** row, `rhpy1_contact_weight` is an estimate of the
     conditional **expected switching weight** for that predicted strip pair.
   - Pairs outside the two lists are omitted (`weight=0` conceptually).

**File to show your supervisor:**

`MyDrive/Sequence_Only_rHpy1_S2_to_S4/final_package/S4_rhpy1_POST_PREDICTION_smoothed.zip`

That archive contains all weighted S4 atom-pair neighbourhood shards and
`S4_rhpy1_postprocess_summary.csv`. The uncompressed per-shard Parquet files
are under `s4_neighbourlists/S4_rhpy1_POST_PREDICTION_smoothed_parts/`.
**For an atom-wise list with individual neighbours and their weights**, show:

`MyDrive/Sequence_Only_rHpy1_S2_to_S4/final_package/S4_rhpy1_POST_PREDICTION_atomwise.zip`

It contains per-shard tables under
`s4_neighbourlists/S4_rhpy1_POST_PREDICTION_atomwise_parts/` with one row per
atom, including zero-neighbour atoms. For each atom, the semicolon-separated
`rhpy1_neighbour_atom_uids` and `rhpy1_neighbour_weights` are in matching order;
`rhpy1_sum_neighbour_weights` is their sum. Each undirected pair is represented
in both atoms' directed lists.
For the untouched inner and strip lists themselves, show files A and B in
`s4_neighbourlists/` or their own ZIPs in `final_package/`.

**Important:** The ZIP and S4 outputs do not exist until the full Colab run
actually finishes. The supplied notebook is source code, not evidence of
completed training, predicted neighbourhoods, or S4 F1.

## The switching function and the distance limitation

For a **known** heavy-atom distance `d`, the 2008 paper's cubic switching shape
can be adapted to the requested fixed bounds as:

```
t = (d - 4.55) / (4.75 - 4.55)
w(d) = 1                       for d <= 4.55 Å
w(d) = 1 - 3*t*t + 2*t*t*t     for 4.55 < d < 4.75 Å
w(d) = 0                       for d >= 4.75 Å
```

It is continuous with continuous first derivative: `w(4.55)=1`,
`w(4.65)=0.5`, `w(4.75)=0`. This is the **fixed-cutoff adaptation**, not the
paper's atom-specific van der Waals radius prescription.

But a predicted contact class / probability is **not a measured distance**.
Therefore, it is impossible to assign the exact `w(d)` to a strip pair using
only a binary class. In particular, assigning a fake midpoint distance
`d=4.65 Å` to every pair or subtracting probabilities is **not** a distance
estimate and does **not** demonstrate physical continuity for individual pairs.

We use a scientifically explicit *expected-value approximation*:

```
q_i = E[w(D_i) | 4.55 < D_i <= 4.75, sequence/features]

inner list A:   pair contribution = 1.0
strip list B:   pair contribution = q_i
outside:        pair contribution = 0.0
```

`q_i` is computed **after** exporting neighbourhoods from pre-existing
S2-trained model quantities:

- Frozen smoothing method **B**: recover conditional strip weight from the
  stored prediction by `q_i = clip((E[w(D_i)] - p_inner_i) / p_strip_i, 0, 1)`
  for `p_strip_i > 1e-6`. This is valid because the fitted method B uses
  `E[w] = p_inner + p_strip*q_i`. No S4 structure is used.
- Frozen method **A**: same expression gives the S2-training-set mean strip
  weight (`w_bar`).
- If the frozen model is method **C** or **D**, its prediction is *not*
  algebraically invertible into `q_i` this way; use `w_bar` fitted exclusively
  on the S2 train split. Also use this conservative fallback when `p_strip`
  is almost zero.
- An **explicit separate predicted distance** named
  `predicted_distance_A` is supported if a genuine distance-regression model
  is added later; then the analytical cubic is evaluated at that prediction.
  This package **does not pretend** such a model is already trained.

`rhpy1_weight_method` records which rule produced each number. This preserves
honesty: the postprocess gives *soft contributions* but cannot prove a genuine
continuous function of **true physical distance** without predicting distance
within the strip.

For the requested rHpy1 neighbour-weight convention, **use only**
`rhpy1_contact_weight`, **not** `expected_switch_weight` (the latter includes
probability of membership and can be below 1 for a hard-selected inner pair).
For reporting uncertainty over all three distance classes, the optional
`probability_weighted_expected_switch` column is separately labelled.

## Running in Google Colab

1. Unzip this code package locally, upload
   `notebook/Sequence_Only_rHpy1_S2_to_S4.ipynb` to Google Colab, and select
   **Runtime → Change runtime type → GPU**.
2. Supply the input files from the original assignment (especially the S4
   FASTA and `MENV calculation.docx`) to `/content` or your Drive project
   `inputs/` directory; see notebook Cell 6.
3. In **Cell 4**, set `RUN_MODE = "smoke"` for a plumbing check, then change
   it to `"full"` for scientific training/prediction of all S4 chains.
4. Run from **Cell 1 through 33** in order. Check the actual S2 validation and
   frozen external S4 metrics in Cell 27; a historical F1 of 0.76 is NOT a
   guaranteed result of this much harder atom-level task.
5. Run **Cell 33b**, which reads the finished A/B outputs and saves the new
   rHpy1 pair weights, atom-wise lists and the postprocess audit summary.
6. Run **Cells 34–38**: Cell 35 tests invariants, Cell 36 produces the
   downloadable weighted pair and weighted atom-wise ZIPs, and Cell 38 records
   its location in the final report.

To rerun just the postprocess after a completed prediction (in a Colab session
where Drive is mounted and the embedded package imported):

```python
from rhpy_seq import postprocess
summary = postprocess.run_after_prediction(PROJECT_ROOT, log=print)
display(summary)
```

The step reads the S2 fit report and frozen selected method from Drive; it
does **not** retrain or inspect S4 structures. It raises an explicit error
if either hard-list export or frozen S2 metadata is missing.

## MMseqs2 failure and leakage caveat

Cell 9 checks and installs compatible MMseqs2 Linux builds **AVX2, SSE4.1,
SSE2** where supported, verifies each executable with `mmseqs version`, and
normalizes `fident` from percentage to fraction for similarity bins. If all
MMseqs2 installs fail (for example network access is blocked), the prior code
falls back to **approximate k-mer similarity**. The notebook prints this as a
warning: **do not claim an alignment-based 30% S2/S4 exclusion** in that case.
It is better to fix network/MMseqs2 and rerun the leakage audit before any
scientific comparison. This code does not falsely mark the fallback as MMseqs2.

## Scope and remaining work

- The program predicts **intrachain** atom contacts for every eligible S4
  chain in `full` mode. It does **not** predict interchain contacts or final
  scalar rHpy1: the latter still requires the functional-group assignment and
  physicochemical quantities mentioned in `README.md`.
- Check `S4_prediction_coverage.csv` for failed/unsupported records and the
  report for counts; never call these "all predicted" unless coverage says so.
- The expected switching weight is post-prediction smoothing for rHpy1 **usage**;
  it changes neither the binary predicted-contact labels nor their F1 score.
- S4 is **test only**, not used to fit the weights or select a cutoff.
