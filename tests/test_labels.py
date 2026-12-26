"""Structure-side label tests on real PDB files (Biopython test structures)."""
from pathlib import Path

import numpy as np
import pytest

from rhpy_seq.labels import (align_reference_to_observed, atom_pair_labels, chain_label_arrays,
                             extract_protein_chains, parse_structure, residue_pair_classes)
from rhpy_seq.sampling import all_residue_pairs

DATA = Path(__file__).parent / "data"
pytestmark = pytest.mark.skipif(not (DATA / "1LCD.pdb.gz").exists(), reason="test structures not present")


def _chain(pdb, chain):
    st = parse_structure(DATA / pdb, pdb[:4])
    rec = [r for r in extract_protein_chains(st, pdb[:4]) if r["chain_id"] == chain][0]
    return rec


def test_mse_mapped_and_no_oxt():
    rec = _chain("1A8O.pdb.gz", "A")
    assert rec["n_modified_mapped"] == 4
    assert rec["observed_sequence"].count("M") >= 4
    names = {a for r in rec["residues"] for a in r["atoms"]}
    assert "OXT" not in names and "SE" not in names


def test_kdtree_labels_match_brute_force():
    rec = _chain("1LCD.pdb.gz", "A")
    seq = rec["observed_sequence"]
    lab = chain_label_arrays(rec, seq, [(i, i) for i in range(len(seq))])
    X = lab["coords_LABEL_ONLY"].astype(np.float64)
    ri = lab["atom_seq_idx"]
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    iu, ju = np.triu_indices(len(X), 1)
    inter = ri[iu] != ri[ju]
    m = inter & (D[iu, ju] <= 4.75)
    assert m.sum() == len(lab["pair_d"])
    # residue minimum distances vs brute force
    L = len(seq)
    pi, pj, cls, mind, known = all_residue_pairs(lab)
    for k in np.random.default_rng(0).choice(len(pi), 300, replace=False):
        a, b = pi[k], pj[k]
        dmin = D[np.ix_(ri == a, ri == b)].min()
        want = 1 if dmin <= 4.55 else (2 if dmin <= 4.75 else 0)
        assert cls[k] == want
    # adjacent residues are always in contact (peptide bond)
    adj = (pj - pi) == 1
    assert np.all(cls[adj] == 1)


def test_alignment_rules():
    pairs, st = align_reference_to_observed("ACDEFGHIK", "ACDEFGHIK")
    assert st == "identical" and len(pairs) == 9
    pairs, st = align_reference_to_observed("MKACDEFGHIKLL", "ACDEFGHIK")
    assert st == "aligned" and pairs[0] == (2, 0)
    pairs, st = align_reference_to_observed("ACDEFGHIK", "ACDQFGHIK")
    assert pairs is None


def test_boundary_inclusive():
    X = np.array([[0, 0, 0], [4.55, 0, 0], [0, 4.75, 0], [0, 0, 4.7500001]], dtype=np.float64)
    out = atom_pair_labels(X, np.array([0, 1, 2, 3]), 4)
    d = dict(zip(zip(out["pair_i"], out["pair_j"]), out["pair_d"]))
    assert (0, 1) in d and (0, 2) in d and (0, 3) not in d
    cls, _ = residue_pair_classes(np.array([0, 0, 0]), np.array([1, 2, 3]), 4, out["res_keys"], out["res_min_d"])
    assert list(cls) == [1, 2, 0]
