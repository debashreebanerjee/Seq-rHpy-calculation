"""Canonical amino-acid heavy-atom chemistry used to generate atom identities
from SEQUENCE ALONE (no structure is read anywhere in this module).

Conventions
-----------
* 20 standard amino acids only.  Heavy atoms only (no hydrogens).
* Backbone atoms N, CA, C, O for every residue.  OXT is NOT generated, because
  (i) whether a C-terminal carboxylate is resolved is unknown from sequence and
  (ii) the training labels exclude OXT, so including it would create atoms the
  model has never been trained on.
* Side-chain atom names follow PDB (wwPDB Chemical Component Dictionary)
  nomenclature, in the conventional PDB file order.
* Ordering of atoms inside a chain is deterministic: residue order, then the
  canonical order below.  Atom identity is therefore fully reproducible.

The 37-name atom vocabulary and 6-element vocabulary are kept IDENTICAL to the
expanded 792-feature scripts (08_prepare_atom_training_data.py) so that the
132 categorical descriptors can be reproduced exactly for the comparison.
"""
from __future__ import annotations

import numpy as np

AA20 = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_INDEX = {a: i for i, a in enumerate(AA20)}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_TO_3 = {v: k for k, v in AA3_TO_1.items()}

# Modified residues that are mapped to their parent ONLY on the structure side
# (labels / evaluation).  The atom-name map renames atoms to the parent names.
# Everything else that is not standard is excluded and audited.
MODIFIED_TO_PARENT = {
    "MSE": ("MET", {"SE": "SD"}),  # selenomethionine
}

BACKBONE_ATOMS = ("N", "CA", "C", "O")
SIDECHAIN_ATOMS = {
    "A": ("CB",),
    "R": ("CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "N": ("CB", "CG", "OD1", "ND2"),
    "D": ("CB", "CG", "OD1", "OD2"),
    "C": ("CB", "SG"),
    "Q": ("CB", "CG", "CD", "OE1", "NE2"),
    "E": ("CB", "CG", "CD", "OE1", "OE2"),
    "G": (),
    "H": ("CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "I": ("CB", "CG1", "CG2", "CD1"),
    "L": ("CB", "CG", "CD1", "CD2"),
    "K": ("CB", "CG", "CD", "CE", "NZ"),
    "M": ("CB", "CG", "SD", "CE"),
    "F": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "P": ("CB", "CG", "CD"),
    "S": ("CB", "OG"),
    "T": ("CB", "OG1", "CG2"),
    "W": ("CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "Y": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "V": ("CB", "CG1", "CG2"),
}
CANONICAL_ATOMS = {aa: BACKBONE_ATOMS + SIDECHAIN_ATOMS[aa] for aa in AA20}
CANONICAL_ATOM_SETS = {aa: frozenset(v) for aa, v in CANONICAL_ATOMS.items()}
MAX_ATOMS_PER_RESIDUE = max(len(v) for v in CANONICAL_ATOMS.values())  # 14 (Trp)

# Vocabulary of the expanded 792-feature schema (kept verbatim for comparability).
ATOM_NAME_VOCAB = ("N", "CA", "C", "O", "OXT", "CB", "CG", "CG1", "CG2", "CD", "CD1",
                   "CD2", "CE", "CE1", "CE2", "CE3", "CZ", "CZ2", "CZ3", "CH2", "ND1",
                   "ND2", "NE", "NE1", "NE2", "NH1", "NH2", "NZ", "OD1", "OD2", "OE1",
                   "OE2", "OG", "OG1", "OH", "SD", "SG")
ATOM_NAME_INDEX = {a: i for i, a in enumerate(ATOM_NAME_VOCAB)}
ELEMENT_VOCAB = ("C", "N", "O", "S", "P", "SE")
ELEMENT_INDEX = {e: i for i, e in enumerate(ELEMENT_VOCAB)}
BACKBONE_SET_792 = frozenset(("N", "CA", "C", "O", "OXT"))

# Sequence-separation bins used as an explicit, sequence-derived feature.
SEPARATION_BIN_EDGES = (1, 2, 3, 4, 5, 7, 12, 24)  # left edges; last bin is >=24
N_SEPARATION_BINS = len(SEPARATION_BIN_EDGES)


def element_of(atom_name: str) -> str:
    """Element of a canonical heavy-atom name (first character for all
    canonical protein heavy atoms: C, N, O, S)."""
    if atom_name == "SE":
        return "SE"
    return atom_name[0]


def separation_bin(sep: np.ndarray) -> np.ndarray:
    """Map |i-j| (>=1) to bin index 0..7."""
    sep = np.asarray(sep)
    edges = np.asarray(SEPARATION_BIN_EDGES)
    return (np.searchsorted(edges, sep, side="right") - 1).astype(np.int16)


def is_canonical_sequence(seq: str) -> bool:
    return len(seq) > 0 and all(c in AA_INDEX for c in seq)


def build_chain_atom_table(sequence: str):
    """Deterministically enumerate canonical heavy atoms for a sequence.

    Returns a dict of numpy arrays (length = number of atoms):
      res_idx (int32, zero-based), aa (U1), atom_name (U4), element (U2),
      is_backbone (bool), atom_vocab_code (int16, index in ATOM_NAME_VOCAB),
      aa_code (int16), atom_order (int16: order inside residue)
    plus 'res_atom_start' / 'res_atom_count' (length L) for O(1) lookup.
    Non-canonical residue letters (X, B, Z, U, O, J) get NO atoms and are
    listed in 'noncanonical_positions'.
    """
    res_idx, aa_l, names, order = [], [], [], []
    start = np.zeros(len(sequence), dtype=np.int64)
    count = np.zeros(len(sequence), dtype=np.int64)
    nonc = []
    for i, aa in enumerate(sequence):
        start[i] = len(names)
        if aa not in CANONICAL_ATOMS:
            nonc.append(i)
            continue
        atoms = CANONICAL_ATOMS[aa]
        count[i] = len(atoms)
        for k, a in enumerate(atoms):
            res_idx.append(i)
            aa_l.append(aa)
            names.append(a)
            order.append(k)
    names_arr = np.asarray(names, dtype="U4")
    table = {
        "res_idx": np.asarray(res_idx, dtype=np.int32),
        "aa": np.asarray(aa_l, dtype="U1"),
        "atom_name": names_arr,
        "element": np.asarray([element_of(a) for a in names], dtype="U2"),
        "is_backbone": np.isin(names_arr, BACKBONE_ATOMS),
        "atom_vocab_code": np.asarray([ATOM_NAME_INDEX[a] for a in names], dtype=np.int16),
        "aa_code": np.asarray([AA_INDEX[a] for a in aa_l], dtype=np.int16),
        "atom_order": np.asarray(order, dtype=np.int16),
        "res_atom_start": start,
        "res_atom_count": count,
        "noncanonical_positions": np.asarray(nonc, dtype=np.int64),
    }
    return table


def atom_is_valid_for_residue(aa: str, atom_name: str) -> bool:
    return aa in CANONICAL_ATOM_SETS and atom_name in CANONICAL_ATOM_SETS[aa]


def n_canonical_atoms(sequence: str) -> int:
    return int(sum(len(CANONICAL_ATOMS[a]) for a in sequence if a in CANONICAL_ATOMS))


def n_inter_residue_atom_pairs(counts: np.ndarray) -> int:
    """Number of unordered atom pairs whose atoms are in DIFFERENT residues."""
    counts = np.asarray(counts, dtype=np.int64)
    n = int(counts.sum())
    return int(n * (n - 1) // 2 - int(np.sum(counts * (counts - 1) // 2)))
