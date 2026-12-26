"""Synthetic test protein: random but deterministic coordinates for every canonical heavy atom
of a short sequence.  Verifies label construction, residue classes, sampling and the
hierarchical probability bookkeeping against brute force (no files, no network)."""
import numpy as np

from rhpy_seq.chemistry import CANONICAL_ATOMS, build_chain_atom_table, n_inter_residue_atom_pairs
from rhpy_seq.labels import chain_label_arrays
from rhpy_seq.sampling import (all_residue_pairs, atom_conditional_rows, atom_pair_distance_lookup,
                               label_atom_index, sample_baseline_a, stratified_sample)
from rhpy_seq.switching import switching_weight

SEQ = "MKTAYIAKQRGWDE"


def synthetic_record(seed=0, drop=(("Y", "OH"),)):
    rng = np.random.default_rng(seed)
    residues = []
    for i, aa in enumerate(SEQ):
        centre = np.array([3.8 * i, 2.0 * np.sin(i), 2.0 * np.cos(i)])
        atoms = {a: centre + rng.normal(scale=1.6, size=3) for a in CANONICAL_ATOMS[aa] if (aa, a) not in drop}
        residues.append(dict(aa=aa, resnum=i + 10, icode="", resname="", modified=False, atoms=atoms))
    return dict(pdb_id="SYN0", chain_id="A", observed_sequence=SEQ, residues=residues)


def test_synthetic_labels_brute_force():
    rec = synthetic_record()
    lab = chain_label_arrays(rec, SEQ, [(i, i) for i in range(len(SEQ))])
    X = lab["coords_LABEL_ONLY"].astype(np.float64)
    ri = lab["atom_seq_idx"]
    assert len(X) == sum(len(CANONICAL_ATOMS[a]) for a in SEQ) - 1          # one dropped atom (Tyr OH)
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    i, j = np.triu_indices(len(X), 1)
    m = (ri[i] != ri[j]) & (D[i, j] <= 4.75)
    assert m.sum() == len(lab["pair_d"])
    assert np.allclose(np.sort(D[i, j][m]), np.sort(lab["pair_d"]), atol=1e-4)
    pi, pj, cls, mind, known = all_residue_pairs(lab)
    for k in range(len(pi)):
        dmin = D[np.ix_(ri == pi[k], ri == pj[k])].min()
        assert cls[k] == (1 if dmin <= 4.55 else 2 if dmin <= 4.75 else 0)
    assert lab["pdb_resnum"][0] == 10


def test_synthetic_sampling_and_atom_rows():
    rec = synthetic_record(1)
    lab = chain_label_arrays(rec, SEQ, [(i, i) for i in range(len(SEQ))])
    pi, pj, cls, _, known = all_residue_pairs(lab)
    rng = np.random.default_rng(0)
    sel = sample_baseline_a((cls == 1).astype(np.int8), rng, 30, 5, 10 ** 6)
    assert len(sel) == min(30, len(cls)) and len(np.unique(sel)) == len(sel)
    idx, pip = stratified_sample(cls, known, rng, 5, 5, 20)
    assert np.all((pip > 0) & (pip <= 1))
    pool = np.flatnonzero(cls >= 1)
    rows = atom_conditional_rows(lab, pi[pool], pj[pool], rng, 1.0, label_atom_index(lab))
    start, count, ra = label_atom_index(lab)
    assert len(rows["cls"]) == int(sum(count[pi[k]] * count[pj[k]] for k in pool))
    d = rows["d"].astype(np.float64)
    assert np.allclose(rows["w"], np.where(np.isfinite(d), switching_weight(np.nan_to_num(d, nan=99)), 0.0))
    # every inner/transition atom pair of the chain lies inside a residue pair of class >= 1
    assert (rows["cls"] >= 1).sum() == len(lab["pair_d"])


def test_sequence_atom_inventory_independent_of_structure():
    rec = synthetic_record(2)
    lab = chain_label_arrays(rec, SEQ, [(i, i) for i in range(len(SEQ))])
    tab = build_chain_atom_table(SEQ)          # inference inventory: from sequence only
    assert len(tab["res_idx"]) == len(lab["atom_seq_idx"]) + 1   # includes the atom missing in the structure
    assert n_inter_residue_atom_pairs(tab["res_atom_count"]) > n_inter_residue_atom_pairs(lab["n_atoms_per_res"])
    d = atom_pair_distance_lookup(lab, lab["pair_i"], lab["pair_j"])
    assert np.allclose(d, lab["pair_d"])
