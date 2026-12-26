import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from rhpy_seq import metrics as M
from rhpy_seq.atomfeat import (N_CAT_132, N_RESATOM, enumerate_atom_pairs_for_residue_pairs, intra_residue_atom_pairs,
                               onehot_132, resatom_codes_for_sequence)
from rhpy_seq.chemistry import (ATOM_NAME_VOCAB, CANONICAL_ATOMS, build_chain_atom_table, n_canonical_atoms,
                                n_inter_residue_atom_pairs, separation_bin)
from rhpy_seq.models import CumulativeCalibrator, assign_regions, candidate_threshold, class_weights, combine_hierarchical

HEAVY = dict(G=4, A=5, S=6, C=6, P=7, V=7, T=7, I=8, L=8, D=8, N=8, M=8, E=9, Q=9, K=9, H=10, F=11, R=11, Y=12, W=14)


def test_heavy_atom_counts():
    for aa, n in HEAVY.items():
        assert len(CANONICAL_ATOMS[aa]) == n
    assert N_RESATOM == sum(HEAVY.values()) == 167


def test_atom_table_deterministic_and_valid():
    seq = "MKTAYIAKQRW"
    t1, t2 = build_chain_atom_table(seq), build_chain_atom_table(seq)
    assert np.array_equal(t1["atom_name"], t2["atom_name"])
    assert len(t1["res_idx"]) == n_canonical_atoms(seq)
    for r, a in zip(t1["res_idx"], t1["atom_name"]):
        assert a in CANONICAL_ATOMS[seq[r]]
    assert "OXT" not in set(t1["atom_name"])
    t3 = build_chain_atom_table("AXG")
    assert list(t3["noncanonical_positions"]) == [1] and t3["res_atom_count"][1] == 0


def test_pair_enumeration_counts():
    seq = "GAWK"
    t = build_chain_atom_table(seq)
    L = len(seq)
    pi, pj = np.triu_indices(L, 1)
    k, a, b = enumerate_atom_pairs_for_residue_pairs(pi, pj, t["res_atom_start"], t["res_atom_count"])
    assert len(k) == n_inter_residue_atom_pairs(t["res_atom_count"])
    assert np.all(t["res_idx"][a] < t["res_idx"][b])
    assert len(set(zip(a, b))) == len(a)
    ik, ia, ib = intra_residue_atom_pairs(t["res_atom_start"], t["res_atom_count"])
    assert len(ik) == sum(n * (n - 1) // 2 for n in t["res_atom_count"])


def test_onehot_132_layout():
    seq = "AW"
    t = build_chain_atom_table(seq)
    ra = resatom_codes_for_sequence(seq, t)
    X = onehot_132(ra[:1], ra[-1:])
    # 6 one-hot blocks + backbone flag of atom 1 (Ala N is backbone; Trp CH2 is not)
    assert X.shape == (1, N_CAT_132) and X.sum() == 7
    assert len(ATOM_NAME_VOCAB) == 37


def test_separation_bins():
    assert list(separation_bin([1, 2, 3, 4, 5, 6, 7, 11, 12, 23, 24, 500])) == [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7]


def test_best_f1_threshold_exact():
    rng = np.random.default_rng(1)
    y = rng.random(3000) < 0.1
    s = np.round(rng.random(3000) * 0.5 + y * 0.3, 3)
    t, f = M.best_f1_threshold(y, s)
    brute = max(f1_score(y, s >= u) for u in np.unique(s))
    assert f == pytest.approx(brute, abs=1e-9)
    assert f1_score(y, s >= t) == pytest.approx(f, abs=1e-9)


def test_weighted_block_equals_expanded_rows():
    rng = np.random.default_rng(2)
    y = rng.random(500) < 0.2
    s = rng.random(500) * 0.9 + 0.05
    # 1000 extra negatives with score 0 represented as one weighted row
    y_e = np.r_[y, np.zeros(1000, bool)]
    s_e = np.r_[s, np.zeros(1000)]
    y_w, s_w, w_w = np.r_[y, False], np.r_[s, 0.0], np.r_[np.ones(500), 1000]
    assert average_precision_score(y_e, s_e) == pytest.approx(average_precision_score(y_w, s_w, sample_weight=w_w))
    r1 = M.binary_report(y_e, s_e)
    r2 = M.binary_report(y_w, s_w, w_w)
    for k in ("average_precision", "roc_auc", "f1", "precision", "recall", "brier", "prevalence"):
        assert r1[k] == pytest.approx(r2[k], rel=1e-9, abs=1e-12)


def test_histogram_ap_close_to_exact():
    rng = np.random.default_rng(3)
    y = rng.random(200000) < 0.03
    s = 1 / (1 + np.exp(-(rng.normal(size=200000) * 2 + y * 3 - 4)))
    exact = average_precision_score(y, s)
    hist = M.ap_from_histogram(*M.score_histogram(y, s))
    assert abs(exact - hist) < 2e-3


def test_mcc_and_confusion():
    r = M.from_confusion(tp=10, fp=5, fn=5, tn=80)
    assert r["precision"] == pytest.approx(2 / 3) and r["f1"] == pytest.approx(2 / 3)
    assert -1 <= r["mcc"] <= 1


def test_hierarchical_coherence():
    rng = np.random.default_rng(4)
    c45, q25, q45 = rng.random(1000), rng.random(1000), rng.random(1000)
    p_in, p_tr, p_out = combine_hierarchical(c45, q25, q45)
    assert np.all((p_in >= 0) & (p_tr >= 0) & (p_out >= 0))
    assert np.allclose(p_in + p_tr + p_out, 1)
    assert np.all(p_in <= c45 + 1e-12) and np.all(p_in + p_tr <= c45 + 1e-12)


def test_calibrator_coherent():
    rng = np.random.default_rng(5)
    n = 5000
    cls = rng.choice(3, size=n, p=[0.9, 0.07, 0.03])
    c25 = np.clip(0.6 * (cls == 1) + rng.random(n) * 0.4, 0, 1)
    c45 = np.clip(rng.random(n), 0, 1)   # deliberately incoherent raw input
    cal = CumulativeCalibrator().fit(c25, c45, cls, np.ones(n))
    a, b = cal.transform(c25, c45)
    assert np.all(a <= b) and np.all((a >= 0) & (b <= 1))


def test_regions_mutually_exclusive():
    p_in = np.array([0.9, 0.1, 0.05, 0.0])
    p_tr = np.array([0.05, 0.6, 0.01, 0.0])
    r = assign_regions(p_in, p_tr, 0.5, 0.3)
    assert list(r) == [1, 2, 0, 0]


def test_class_weights_balanced():
    y = np.array([0] * 90 + [1] * 10)
    w = class_weights(y, np.ones(100), "balanced")
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())


def test_candidate_threshold_recall():
    rng = np.random.default_rng(6)
    cls = rng.choice(2, size=10000, p=[0.95, 0.05])
    s = rng.random(10000) * 0.5 + 0.5 * cls
    t = candidate_threshold(s, cls, np.ones(10000), 0.99)
    assert ((s >= t) & (cls == 1)).sum() / (cls == 1).sum() >= 0.99
