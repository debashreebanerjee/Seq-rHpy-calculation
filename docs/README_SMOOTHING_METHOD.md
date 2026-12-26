# Smoothing method: from a hard 4.55 Å cutoff to a predicted expected switching weight

## 1. The original switching function (Bandyopadhyay & Mehler 2008, Eq. 2)

**Source.** D. Bandyopadhyay and E. L. Mehler, *Quantitative expression of protein heterogeneity:
Response of amino acid side chains to their local environment*, Proteins 72(2):646–659 (2008),
doi:10.1002/prot.21958. PDF: https://cysduf.bits-hyderabad.ac.in/static/Proteins2008.pdf

> I could only read the paper through a text-extraction tool, and that extraction garbles the
> equation typesetting. The form below is the reconstruction. The implemented polynomial is
> unit-tested to be identical to it (`switching_weight_paper_form`). **Please check it against the
> printed PDF.**

The distance scaling of environment atom b with respect to atom a of the imbedded group A, written
in the distance r = r_ab, is:

```
d_b(r) = 1                                                  r ≤ r_m
d_b(r) = (r_e − r)² (r_e + 2r − 3 r_m) / (r_e − r_m)³       r_m < r < r_e        (Eq. 2)
d_b(r) = 0                                                  r ≥ r_e
```

The radii depend on atom type. r_m = r_vdW(a) + 2.275 Å, where 2.275 Å is the van der Waals radius
of Cα. Polar N/O receive an extra 0.2 Å for the polar hydrogen. Then r_e = r_m + 0.2 Å.

Eq. 2 enters Eq. 1:

```
Hpy_A = Σ_{b ∉ A} F_b · max_{a ∈ A} d_b(r_ab)          (Eq. 1; F_b = Rekker fragmental constant)
tHpy  = f·Hpy + (1 − f)·Hpy_S,      rHpy = tHpy / Hpy_S          (Eq. 3; f = buried fraction)
```

## 2–3. The fixed-cutoff adaptation used in this project

With t = (d − 4.55)/0.20, the weight is

```
w(d) = 1                          d ≤ 4.55 Å
w(d) = 1 − 3t² + 2t³              4.55 < d < 4.75 Å
w(d) = 0                          d ≥ 4.75 Å
```

This is algebraically identical to Eq. 2 with r_m = 4.55 Å and r_e = 4.75 Å: substitute
r_e − r = Δ(1 − t) and r_e + 2r − 3r_m = Δ(1 + 2t). **The interval is the same for every atom pair.**
That makes it an adaptation of the paper, not its complete atom-type-dependent scheme. The 4.55 Å
inner bound is close to r_vdW(C) + 2.275 Å for a carbon target; this is an interpretation, not a
statement from the paper. The 0.20 Å width is the paper's shell width.

**Smoothness, verified by unit tests:**

* w is continuous everywhere.
* w′ is continuous: w′ = 6t(t − 1)/Δ, which is 0 at both boundaries.
* **w″ is NOT continuous.** w″(4.55⁺) = −6/Δ² = −150 Å⁻² and w″(4.75⁻) = +150 Å⁻², while w″ = 0
  outside the interval. The cubic is therefore C¹ but not C². The requirement for continuous
  second derivatives cannot be met by Eq. 2 as reconstructed, even though the paper's text claims
  it. If C² is required, `SWITCH_FUNCTION="quintic_c2"` gives w = 1 − 10t³ + 15t⁴ − 6t⁵. That is
  **not** the paper's function, so it is off by default.

![switching function](docs/figures/switching_function.png)

## 4. Why 4.55–4.75 Å?

* 4.55 Å is the laboratory's heavy-atom contact definition used throughout the original work.
* 0.20 Å is the paper's shell width (r_e = r_m + 0.2 Å), chosen "to avoid contributions beyond the
  first vdW interaction shell".

## 5. Why predicted contacts do not reveal distances

At inference only sequence-derived features x are available. A classifier estimates P(D ∈ region | x).
The conditional distribution of D inside a 0.2 Å strip is essentially unidentifiable from sequence,
because crystal coordinate error alone is around 0.1–0.3 Å. Substituting a probability for a
distance, or inventing a distance from a probability, would be a category error. **Neither is done.**

## 6. The estimand: the expected switching weight

The exported quantity is the conditional expectation

```
E[w(D) | x] = P(D ≤ 4.55 | x)·1 + P(4.55 < D ≤ 4.75 | x)·E[w(D) | D in strip, x] + P(D > 4.75 | x)·0
```

This is a well-defined function of the predictive distribution. It is the best predictor of w(D)
under squared error, and it is what a downstream sum (Eq. 1) needs in expectation, because the sum
of expectations is the expectation of the sum.

## 7. Alternatives tested (all trained on S2 FIT structures only)

| Method | Expected weight | Trained target |
|---|---|---|
| **A** constant transition weight | p_in + p_tr · w̄,  w̄ = mean w(d) of S2-train transition pairs | w̄ (natural-weighted mean) |
| **B** conditional transition weight | p_in + p_tr · ŵ(x),  ŵ ∈ [0,1] | LightGBM regression of w(d) on transition rows only |
| **C** direct soft-weight regression | P(res ≤ 4.75 \| x) · g(x) | LightGBM cross-entropy objective on targets w(d) ∈ [0,1] for atom pairs inside true residue contacts, then isotonic recalibration on the S2 calibration fold |
| **D** fine distance bins | P(res ≤ 4.75 \| x) · (q_in + Σ_k q_k · w̄_k) | (2+K)-class model; K = 4 bins of 0.05 Å; w̄_k = mean w in bin k |

Here p_in and p_tr come from the selected hierarchical model:
p_in = P(res ≤ 4.75)·q25 and p_tr = P(res ≤ 4.75)·(q45 − q25).

Under a uniform distance density across the strip, w̄ = 0.5. Under a density proportional to r²,
w̄ = 0.491. The empirical S2 value is computed in Cell 22. The local plumbing test gave 0.469, but
that number came from 18 Biopython test chains, not from S2.

## 8. Selection and evidence

Cell 24 selects S* on S2 validation (`validation_results/smoothing_comparison.csv`). The primary
criterion is the **per-atom aggregated error**: the mean absolute error of Σ_b E[w_ab] against the
structural Σ_b w(d_ab) over every observed atom. That is the quantity rHpy consumes. The simplest
method (A < B < C < D) whose paired PDB-grouped bootstrap difference to the best includes 0 is chosen.

Also reported:

* pair-level MAE and RMSE over **all** observed atom pairs (exact accounting)
* MAE and RMSE over relevant pairs
* Pearson and Spearman correlation
* transition-pair MAE and bias
* reliability of E[w] (`smoothing_expected_weight_calibration.csv`, figure `expected_weight_calibration.png`)
* the uncalibrated-vs-calibrated comparison (rows `probabilities = raw` vs `cal`). Uncalibrated
  probabilities from re-balanced training inflate E[w] sums; this is the calibration effect the
  brief asked to quantify.

**No method is preferred in advance.** Expect A ≈ B if sequence features carry no information about
position inside the strip.

## 9. Training targets

* For each atom pair inside a true residue contact (S2 fit structures): class (inner / transition /
  outside), d, and w(d) from `switching.switching_weight`.
* Rows carry natural weights 1/(π_residue · π_atom), which reconstruct the unsampled distribution.
  Class balancing is an explicit, documented re-weighting.

## 10. Calibration of the transition weights

* **Residue and conditional atom probabilities.** Isotonic calibration is applied to each
  cumulative probability on the S2 calibration fold. Coherence (P≤4.55 ≤ P≤4.75) is enforced after
  calibration, and the violation rate before enforcement is recorded.
* **Method C.** The output is isotonic-recalibrated against w on the calibration fold.
* **Methods A and D.** These use natural-weighted means.

## 11. Functional-group aggregation (Eq. 1)

The structural formula takes `max_{a∈A} d_b(r_ab)`. With predictions, **E[max_a W_a] ≠ max_a E[W_a]**.
`rhpy_interface` offers three aggregations:

* `max_expected` = max_a E[w_ab]. This is a lower bound (Jensen's inequality: max is convex).
* `independent_expected_max`, exact if the W_a were independent three-point variables
  (0, v̄, 1): `1 − Π(1−p_in) + v̄(Π(1−p_in) − Π p_out)`. The atoms of one group are positively
  correlated, so this tends to overestimate.
* `sum_upper_bound` = min(1, Σ_a E[w_ab]). This is an upper bound.

Same-group environment atoms are excluded (B ≠ A); intra-residue atoms of other groups are included.
All three aggregations are validated against structure on S2 validation, using provisional
backbone/side-chain groups and unit F_b (`group_aggregation_provisional_groups.csv`). Replace the
provisional groups with the paper's Supplementary Fig. S1 groups before computing rHpy.

## 12. How the hard discontinuity is avoided, and what continuity does not mean

As a **function of distance**, w(d) has no jump at 4.55 Å. The exported E[w | x] is a probability-
weighted average of w over the predictive distribution of D, so it also has no jump: an atom pair
does not flip from contributing 1 to contributing 0 when a prediction crosses a threshold.

However, the **statistical predictor is not a smooth function of any physical coordinate**:

* E[w | x] is a piecewise-constant function of tree-model features.
* Two nearly identical sequences can receive different values.
* The smoothness of the *target* function does not make the *predictions* continuous in anything
  physical.

The method removes the discontinuity of the scoring rule, not the uncertainty of the predictor.

## 13. What remains approximate and what needs coordinates

**Approximations:**

* the fixed interval instead of atom-type radii
* heavy atoms only (no polar-H extension, no OXT)
* no interchain environment
* the intra-residue prior ignores rotamer context
* the max aggregation (Section 11)
* calibration transfers from S2 to S4 only as well as the distributions match

**Needs actual coordinates:**

* the exact per-pair weight w(d_ab)
* the exact atom-type-specific r_m and r_e
* the buried fraction (GEPOL93)
* hydrogen placement

## 14. Implementation map

| What | Where | Notebook cell |
|---|---|---|
| w(d), derivatives, regions, bins, E[max] helpers | `switching.py` | 22, 28 |
| Methods A–D | `smoothing.py`, `pipeline.fit_smoothing_and_prior` | 22 |
| comparison and selection | `selection.smoothing_level`, `selection.select_and_freeze` | 23–24 |
| inference E[w] | `predict._expected_weight` | 26 |
| aggregation, rHpy | `rhpy_interface.py` | 38 |
| unit tests | `tests/test_switching.py` | 35 |

## 15. Numerical example (HYPOTHETICAL probabilities, for illustration only)

Target group A has atoms a1 and a2. Environment atom b is in a different residue. The value w̄ = 0.47
is hypothetical; the real value comes from Cell 22.

| pair | P(res≤4.75) | q25 | q45 | p_in | p_tr | p_out | E[w] (Method A) |
|---|---|---|---|---|---|---|---|
| a1–b | 0.80 | 0.30 | 0.40 | 0.24 | 0.08 | 0.68 | 0.24 + 0.08×0.47 = **0.2776** |
| a2–b | 0.50 | 0.10 | 0.30 | 0.05 | 0.10 | 0.85 | 0.05 + 0.10×0.47 = **0.0970** |

Contribution of b to Hpy_A, with unit F_b:

* max_expected = 0.2776
* independent E[max] = 1 − 0.76·0.95 + 0.47(0.722 − 0.68·0.85) = **0.3457**
* sum bound = min(1, 0.3746) = 0.3746

For comparison, a hard 4.55 Å rule on thresholded predictions would give 0 or 1 for this
environment atom, depending on which side of the threshold p_in falls.
