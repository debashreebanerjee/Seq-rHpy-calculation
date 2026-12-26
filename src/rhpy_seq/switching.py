"""Analytical switching function and probabilistic expected-weight helpers.

Bandyopadhyay & Mehler (2008), Proteins, Eq. (2) (CHARMM-type switch, in r):

    d_b(r) = 1                                              r <= r_m
    d_b(r) = (r_e - r)^2 (r_e + 2 r - 3 r_m) / (r_e - r_m)^3   r_m < r < r_e
    d_b(r) = 0                                              r >= r_e

With t = (r - r_m)/(r_e - r_m) this is exactly  w = 1 - 3 t^2 + 2 t^3.
In the 2008 paper r_m depends on the van der Waals radius of the target atom
(r_m = r_a + 2.275 A; r_e = r_m + 0.2 A).  THIS PROJECT uses the FIXED adaptation
r_m = 4.55 A, r_e = 4.75 A for every atom pair (documented in
README_SMOOTHING_METHOD.md); it is not the paper's complete atom-type scheme.

Smoothness (verified in tests/test_switching.py):
  * w is continuous and has a continuous FIRST derivative at both boundaries.
  * The SECOND derivative of the cubic is NOT continuous: w''(r_m+) = -6/D^2 and
    w''(r_e-) = +6/D^2 while w'' = 0 outside.  If C2 continuity is required,
    the quintic 'smootherstep' 1 - 10t^3 + 15t^4 - 6t^5 can be selected
    (SWITCH_FUNCTION='quintic_c2'); it is NOT the paper's function.
"""
from __future__ import annotations

import numpy as np

R_INNER = 4.55
R_OUTER = 4.75

REGION_OUTSIDE = 0
REGION_INNER = 1
REGION_TRANSITION = 2
REGION_NAMES = {0: "outside", 1: "inner_0_to_4p55", 2: "transition_4p55_to_4p75"}


def _t(d, r_in, r_out):
    return (np.asarray(d, dtype=np.float64) - r_in) / (r_out - r_in)


def switching_weight(d, r_in: float = R_INNER, r_out: float = R_OUTER, kind: str = "charmm_cubic"):
    d = np.asarray(d, dtype=np.float64)
    t = np.clip(_t(d, r_in, r_out), 0.0, 1.0)
    if kind == "charmm_cubic":
        w = 1.0 - 3.0 * t ** 2 + 2.0 * t ** 3
    elif kind == "quintic_c2":
        w = 1.0 - 10.0 * t ** 3 + 15.0 * t ** 4 - 6.0 * t ** 5
    else:
        raise ValueError(f"Unknown switching function {kind!r}")
    w = np.where(d <= r_in, 1.0, np.where(d >= r_out, 0.0, w))
    return w


def switching_weight_paper_form(d, r_m: float = R_INNER, r_e: float = R_OUTER):
    """Literal transcription of the Eq. (2) polynomial (for cross-checking)."""
    d = np.asarray(d, dtype=np.float64)
    mid = (r_e - d) ** 2 * (r_e + 2.0 * d - 3.0 * r_m) / (r_e - r_m) ** 3
    return np.where(d <= r_m, 1.0, np.where(d >= r_e, 0.0, mid))


def switching_weight_derivative(d, r_in=R_INNER, r_out=R_OUTER, kind="charmm_cubic"):
    d = np.asarray(d, dtype=np.float64)
    D = r_out - r_in
    t = _t(d, r_in, r_out)
    inside = (d > r_in) & (d < r_out)
    if kind == "charmm_cubic":
        g = (-6.0 * t + 6.0 * t ** 2) / D
    else:
        g = (-30.0 * t ** 2 + 60.0 * t ** 3 - 30.0 * t ** 4) / D
    return np.where(inside, g, 0.0)


def switching_weight_second_derivative(d, r_in=R_INNER, r_out=R_OUTER, kind="charmm_cubic"):
    d = np.asarray(d, dtype=np.float64)
    D = r_out - r_in
    t = _t(d, r_in, r_out)
    inside = (d > r_in) & (d < r_out)
    if kind == "charmm_cubic":
        g = (-6.0 + 12.0 * t) / D ** 2
    else:
        g = (-60.0 * t + 180.0 * t ** 2 - 120.0 * t ** 3) / D ** 2
    return np.where(inside, g, 0.0)


def region_of_distance(d, r_in=R_INNER, r_out=R_OUTER):
    """0 = outside (d > 4.75), 1 = inner (d <= 4.55), 2 = transition (4.55 < d <= 4.75)."""
    d = np.asarray(d, dtype=np.float64)
    return np.where(d <= r_in, REGION_INNER,
                    np.where(d <= r_out, REGION_TRANSITION, REGION_OUTSIDE)).astype(np.int8)


def transition_bin_edges(n_bins: int, r_in=R_INNER, r_out=R_OUTER):
    return np.linspace(r_in, r_out, n_bins + 1)


def transition_bin_of_distance(d, n_bins: int, r_in=R_INNER, r_out=R_OUTER):
    """Bin index 0..n_bins-1 for transition distances (r_in, r_out]; -1 otherwise."""
    d = np.asarray(d, dtype=np.float64)
    edges = transition_bin_edges(n_bins, r_in, r_out)
    b = np.searchsorted(edges, d, side="left") - 1
    ok = (d > r_in) & (d <= r_out)
    return np.where(ok, np.clip(b, 0, n_bins - 1), -1).astype(np.int8)


# ----------------------------------------------------------------------------
# Expected weights from class probabilities (NO distances are invented)
# ----------------------------------------------------------------------------

def expected_weight_from_probs(p_inner, p_transition, conditional_transition_weight):
    """E[w] = P(inner)*1 + P(transition)*E[w | transition, x] + P(outside)*0.

    conditional_transition_weight is a scalar (Method A) or an array (Method B).
    The result is clipped to [0, 1].
    """
    e = np.asarray(p_inner, dtype=np.float64) + \
        np.asarray(p_transition, dtype=np.float64) * np.asarray(conditional_transition_weight, dtype=np.float64)
    return np.clip(e, 0.0, 1.0)


def expected_max_bounds(expected_weights):
    """Bounds on E[max_a W_a] for W_a in [0,1] given only E[W_a]:
         max_a E[W_a]  <=  E[max_a W_a]  <=  min(1, sum_a E[W_a]).
    The lower bound is Jensen (max is convex); the upper bound uses max <= sum
    for non-negative variables.  Neither is an equality in general."""
    e = np.asarray(expected_weights, dtype=np.float64)
    if e.size == 0:
        return 0.0, 0.0
    return float(e.max()), float(min(1.0, e.sum()))


def expected_max_independent(p_inner, p_transition, transition_weight):
    """E[max_a W_a] EXACTLY under the (strong, generally false) assumption that the
    W_a are independent three-point variables:
        W_a = 1 w.p. p_inner[a];  = v_a w.p. p_transition[a];  = 0 otherwise,
    where v_a = transition_weight[a] (Method A/B conditional weight, in [0,1]).

    Uses E[M] = integral_0^1 P(M > s) ds = integral_0^1 (1 - prod_a F_a(s)) ds with
    piecewise-constant CDFs F_a(s).
    """
    pi = np.asarray(p_inner, dtype=np.float64).ravel()
    pt = np.asarray(p_transition, dtype=np.float64).ravel()
    v = np.broadcast_to(np.asarray(transition_weight, dtype=np.float64), pi.shape).ravel()
    if pi.size == 0:
        return 0.0
    po = np.clip(1.0 - pi - pt, 0.0, 1.0)
    breaks = np.unique(np.concatenate([[0.0, 1.0], np.clip(v, 0.0, 1.0)]))
    total = 0.0
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        if hi <= lo:
            continue
        s = 0.5 * (lo + hi)
        # F_a(s) = P(W_a <= s): outside mass always; transition mass if v_a <= s
        F = po + np.where(v <= s, pt, 0.0)
        total += (hi - lo) * (1.0 - float(np.prod(np.clip(F, 0.0, 1.0))))
    return float(total)
