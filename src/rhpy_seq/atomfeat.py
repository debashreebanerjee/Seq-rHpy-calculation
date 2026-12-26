"""Sequence-derived atom-pair feature construction (shared by training and inference).

Every feature here is computable from the amino-acid sequence (+ ESM attention
features of the residue pair).  No coordinates, labels or structure inventories.

Atom identity is encoded by a 'resatom' code: an integer 0..166 enumerating every
(residue type, canonical heavy atom) combination in chemistry.CANONICAL_ATOMS.
Orientation convention: atom 'i' always belongs to the residue with the LOWER
sequence index (ri < rj); intra-residue pairs are handled separately.

Layouts
  D1   : [resatom_i, resatom_j, elem_i, elem_j, bb_i, bb_j, sepbin, log1p(sep)]        (8)
  D2   : D1 + first N_PCA principal components of the 660 ESM features              (8+k)
  D792 : exact expanded-script schema: 660 ESM + 132 one-hot descriptors             (792)
"""
from __future__ import annotations

import numpy as np

from .chemistry import (AA20, AA_INDEX, ATOM_NAME_INDEX, ATOM_NAME_VOCAB, BACKBONE_ATOMS,
                        BACKBONE_SET_792, CANONICAL_ATOMS, ELEMENT_INDEX, ELEMENT_VOCAB,
                        element_of, separation_bin)

_codes = []
for _aa in AA20:
    for _k, _a in enumerate(CANONICAL_ATOMS[_aa]):
        _codes.append((_aa, _a, _k))
N_RESATOM = len(_codes)                     # 167
RESATOM_INDEX = {(aa, a): i for i, (aa, a, _) in enumerate(_codes)}
RESATOM_AA = np.array([AA_INDEX[aa] for aa, _, _ in _codes], dtype=np.int16)
RESATOM_NAME = np.array([a for _, a, _ in _codes], dtype="U4")
RESATOM_VOCAB = np.array([ATOM_NAME_INDEX[a] for _, a, _ in _codes], dtype=np.int16)
RESATOM_ELEM = np.array([ELEMENT_INDEX[element_of(a)] for _, a, _ in _codes], dtype=np.int16)
RESATOM_BB = np.array([a in BACKBONE_ATOMS for _, a, _ in _codes], dtype=np.int8)
RESATOM_BB792 = np.array([a in BACKBONE_SET_792 for _, a, _ in _codes], dtype=np.int8)

D1_NAMES = ["resatom_i", "resatom_j", "elem_i", "elem_j", "backbone_i", "backbone_j", "sep_bin", "log1p_sep"]
D1_CATEGORICAL = [0, 1, 2, 3, 6]
N_CAT_132 = 2 * len(AA20) + 2 * (len(ATOM_NAME_VOCAB) + 1) + 2 * (len(ELEMENT_VOCAB) + 1) + 2
assert N_CAT_132 == 132


def resatom_codes_for_sequence(sequence: str, atom_table):
    return np.array([RESATOM_INDEX[(aa, a)] for aa, a in zip(atom_table["aa"], atom_table["atom_name"])],
                    dtype=np.int16)


def resatom_code(aa: str, atom_name: str) -> int:
    return RESATOM_INDEX[(aa, atom_name)]


def d1_features(ra_i, ra_j, sep) -> np.ndarray:
    ra_i = np.asarray(ra_i, dtype=np.int64)
    ra_j = np.asarray(ra_j, dtype=np.int64)
    sep = np.asarray(sep, dtype=np.int64)
    F = np.empty((len(ra_i), 8), dtype=np.float32)
    F[:, 0] = ra_i
    F[:, 1] = ra_j
    F[:, 2] = RESATOM_ELEM[ra_i]
    F[:, 3] = RESATOM_ELEM[ra_j]
    F[:, 4] = RESATOM_BB[ra_i]
    F[:, 5] = RESATOM_BB[ra_j]
    F[:, 6] = separation_bin(sep)
    F[:, 7] = np.log1p(sep)
    return F


def d2_features(ra_i, ra_j, sep, pcs_rows) -> np.ndarray:
    return np.hstack([d1_features(ra_i, ra_j, sep), np.asarray(pcs_rows, dtype=np.float32)])


def onehot_132(ra_i, ra_j) -> np.ndarray:
    """Exact re-implementation of 08_prepare_atom_training_data.encode_pairs descriptors."""
    ra_i = np.asarray(ra_i, dtype=np.int64)
    ra_j = np.asarray(ra_j, dtype=np.int64)
    n = len(ra_i)
    X = np.zeros((n, N_CAT_132), dtype=np.float32)
    r = np.arange(n)
    off = 0
    X[r, off + RESATOM_AA[ra_i]] = 1; off += len(AA20)
    X[r, off + RESATOM_AA[ra_j]] = 1; off += len(AA20)
    X[r, off + RESATOM_VOCAB[ra_i]] = 1; off += len(ATOM_NAME_VOCAB) + 1
    X[r, off + RESATOM_VOCAB[ra_j]] = 1; off += len(ATOM_NAME_VOCAB) + 1
    X[r, off + RESATOM_ELEM[ra_i]] = 1; off += len(ELEMENT_VOCAB) + 1
    X[r, off + RESATOM_ELEM[ra_j]] = 1; off += len(ELEMENT_VOCAB) + 1
    X[:, off] = RESATOM_BB792[ra_i]
    X[:, off + 1] = RESATOM_BB792[ra_j]
    return X


def d792_features(esm_rows, ra_i, ra_j) -> np.ndarray:
    return np.hstack([np.asarray(esm_rows, dtype=np.float32), onehot_132(ra_i, ra_j)])


def build_layout(layout: str, ra_i, ra_j, sep, esm_rows=None, pca=None):
    if layout == "D1":
        return d1_features(ra_i, ra_j, sep)
    if layout == "D2":
        return d2_features(ra_i, ra_j, sep, pca.transform(np.asarray(esm_rows, dtype=np.float32)))
    if layout == "D792":
        return d792_features(esm_rows, ra_i, ra_j)
    raise ValueError(layout)


def categorical_indices(layout: str):
    return D1_CATEGORICAL if layout in ("D1", "D2") else []


def enumerate_atom_pairs_for_residue_pairs(ri, rj, res_atom_start, res_atom_count):
    """All canonical atom pairs (a in residue ri, b in residue rj) for each residue
    pair k.  Returns (k_index, atom_a, atom_b) as int arrays, deterministic order."""
    ri = np.asarray(ri, dtype=np.int64)
    rj = np.asarray(rj, dtype=np.int64)
    ci = res_atom_count[ri]
    cj = res_atom_count[rj]
    n = ci * cj
    total = int(n.sum())
    k = np.repeat(np.arange(len(ri)), n)
    if total == 0:
        e = np.empty(0, dtype=np.int64)
        return e, e, e
    offs = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    cj_rep = np.repeat(cj, n)
    a = np.repeat(res_atom_start[ri], n) + offs // np.maximum(cj_rep, 1)
    b = np.repeat(res_atom_start[rj], n) + offs % np.maximum(cj_rep, 1)
    return k, a, b


def intra_residue_atom_pairs(res_atom_start, res_atom_count):
    """All unordered canonical atom pairs within each residue (a<b)."""
    ks, as_, bs = [], [], []
    for r, (s, c) in enumerate(zip(res_atom_start, res_atom_count)):
        if c < 2:
            continue
        ii, jj = np.triu_indices(int(c), k=1)
        ks.append(np.full(len(ii), r))
        as_.append(s + ii)
        bs.append(s + jj)
    if not ks:
        e = np.empty(0, dtype=np.int64)
        return e, e, e
    return np.concatenate(ks), np.concatenate(as_), np.concatenate(bs)


def atom_chunk_rows(n_features: int, budget_bytes: float = 2.5e8) -> int:
    """Rows per chunk so that one float32 feature block stays within ~250 MB."""
    return int(max(20_000, min(1_000_000, budget_bytes // (4 * max(1, n_features + 660)))))
