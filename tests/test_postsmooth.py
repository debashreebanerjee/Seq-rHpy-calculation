import numpy as np
import pandas as pd
import pytest

from rhpy_seq.postsmooth import (atom_counts, check_smoothed, group_unit_hpy, midpoint_weight, region_codes,
                                 rhpy1_weights, smooth_neighbour_table, strip_weight)
from rhpy_seq.rhpy_interface import provisional_groups
from rhpy_seq.switching import switching_weight


def test_region_labels_and_codes():
    assert list(region_codes(["inner_0_to_4p55", "transition_4p55_to_4p75", "none"])) == [1, 2, 0]
    assert list(region_codes(np.array([0, 1, 2]))) == [0, 1, 2]
    with pytest.raises(ValueError):
        region_codes(["bogus"])


def test_inner_kept_as_is_strip_smoothed_outside_zero():
    reg = np.array([1, 1, 2, 2, 0])
    for mode, wb in (("midpoint", None), ("wbar", 0.46)):
        s = rhpy1_weights(reg, mode, wbar=wb)
        assert np.all(s[:2] == 1.0) and s[4] == 0.0
        assert np.allclose(s[2:4], 0.5 if mode == "midpoint" else 0.46)
    s = rhpy1_weights(reg, "conditional", conditional=np.array([9, 9, 0.2, 0.8, 9]))
    assert np.allclose(s, [1, 1, 0.2, 0.8, 0])


def test_midpoint_is_half_for_both_switch_functions():
    assert midpoint_weight("charmm_cubic") == pytest.approx(0.5, abs=1e-12)
    assert midpoint_weight("quintic_c2") == pytest.approx(0.5, abs=1e-12)


def test_exact_mode_equals_structural_definition():
    d = np.array([4.56, 4.60, 4.65, 4.74, 4.75])
    assert np.allclose(strip_weight("exact", len(d), distance=d), switching_weight(d))
    with pytest.raises(ValueError):
        strip_weight("exact", 1, distance=np.array([4.50]))      # an inner distance is not a strip neighbour


def test_reference_modes():
    reg = np.array([1, 2, 0])
    assert np.allclose(rhpy1_weights(reg, "hard_4p55"), [1, 0, 0])
    assert np.allclose(rhpy1_weights(reg, "hard_4p75"), [1, 1, 0])


def test_conditional_needs_column_and_falls_back_on_nan():
    A = pd.DataFrame(dict(pair_id=["p1"], atom_i_uid=["a"], atom_j_uid=["b"]))
    B = pd.DataFrame(dict(pair_id=["p2"], atom_i_uid=["a"], atom_j_uid=["c"]))
    with pytest.raises(KeyError):
        smooth_neighbour_table(A, B, "conditional", wbar=0.47)
    B["strip_conditional_weight"] = [np.nan]
    sm = smooth_neighbour_table(A, B, "conditional", wbar=0.47)
    assert sm.rhpy1_weight.tolist() == [1.0, 0.47]


def test_table_and_counts():
    A = pd.DataFrame(dict(pair_id=["p1", "p2"], atom_i_uid=["a", "a"], atom_j_uid=["b", "c"]))
    B = pd.DataFrame(dict(pair_id=["p3", "p4"], atom_i_uid=["b", "a"], atom_j_uid=["c", "d"],
                          strip_conditional_weight=[0.3, 0.9]))
    sm = smooth_neighbour_table(A, B, "conditional", wbar=0.47)
    ck = check_smoothed(sm, 2, 2)
    assert all(ck.values()), ck
    cnt = atom_counts(sm, atoms=pd.DataFrame(dict(atom_uid=list("abcdz")))).set_index("atom_uid")
    assert cnt.loc["a"].rhpy1_smoothed_count == pytest.approx(2.9)
    assert cnt.loc["a"].n_inner_neighbours == 2 and cnt.loc["a"].n_strip_neighbours == 1
    assert cnt.loc["z"].rhpy1_smoothed_count == 0 and cnt.loc["z"].count_hard_4p75 == 0
    assert np.allclose(cnt.rhpy1_smoothed_count, cnt.n_inner_neighbours + cnt.sum_strip_weights)


def test_group_unit_hpy_uses_max_over_group_atoms():
    # residue 0 (ALA) backbone group BB; environment atom = residue 5 CB.  Two BB atoms see it:
    # one inner (1.0) and one in the strip (0.4) -> the group counts it once with max = 1.0
    sm = pd.DataFrame(dict(chain_uid="X_A", res_i_idx0=[0, 0], res_i_aa=["A", "A"], atom_i=["N", "O"],
                           res_j_idx0=[5, 5], res_j_aa=["A", "A"], atom_j=["CB", "CB"],
                           rhpy1_weight=[0.4, 1.0], rhpy1_region=["strip_4p55_to_4p75", "inner_0_to_4p55"]))
    g = group_unit_hpy(sm, provisional_groups())
    bb0 = g[(g.res_idx0 == 0) & (g.group_id == "BB")]
    assert bb0.unit_hpy_smoothed.iloc[0] == pytest.approx(1.0) and bb0.n_env_atoms.iloc[0] == 1


def _synthetic_validation_chain():
    """5 residue pairs, one atom pair each: inner, inner, strip (4.60), strip (4.70), outside."""
    d = np.array([3.9, 4.1, 4.60, 4.70, 6.0])
    w = switching_weight(d)
    cls = np.array([1, 1, 2, 2, 0], dtype=np.int8)
    ai, aj = np.array([0, 1, 2, 3, 4]), np.array([1, 2, 3, 4, 5])
    true_sum = np.zeros(6)
    np.add.at(true_sum, ai, w)
    np.add.at(true_sum, aj, w)
    c25 = np.array([1, 1, 0, 0, 0], dtype=np.float32)
    c45 = np.array([1, 1, 1, 1, 0], dtype=np.float32)
    return dict(pdb_id=np.asarray("1ABC"), a_U=np.arange(5), U_idx=np.arange(5), a_obs=np.ones(5, bool),
                res_B_c25=c25, res_B_c45=c45, a_cls=cls, a_w=w.astype(np.float32), a_atom_i=ai, a_atom_j=aj,
                sm_B_what=np.array([0.5, 0.5, w[2], w[3], 0.5], dtype=np.float32),
                sm_C_g=np.zeros(5, np.float32), sm_D_e=np.zeros(5, np.float32),
                atom_true_wsum=true_sum.astype(np.float32))


def test_posthoc_level_on_known_truth():
    from rhpy_seq.selection import posthoc_level
    cfg = dict(N_BOOTSTRAP=20, SEED=0, STORE_MIN_PROB=0.01, SWITCH_FUNCTION="charmm_cubic")
    chains = [_synthetic_validation_chain()]
    th = dict(atom_inner=0.5, atom_transition=0.5)
    df, comp, chosen, best, ev = posthoc_level(cfg, chains, "B", "D0", 0.0, {"wbar": 0.5}, th, "A", print)
    m = df.set_index("scheme").atom_count_mae
    assert m["oracle_exact_strip_weight"] == pytest.approx(0, abs=1e-9)
    assert m["conditional"] == pytest.approx(0, abs=1e-6)            # w_hat equals the true strip weights here
    assert m["hard_4p55"] > m["midpoint"] and m["hard_4p75"] > m["midpoint"]
    assert chosen in ("midpoint", "wbar", "conditional")
    assert comp.set_index("predicted").loc["pred_strip", "truly_strip"] == 2
