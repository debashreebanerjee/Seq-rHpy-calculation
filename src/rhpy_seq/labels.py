"""STRUCTURE SIDE ONLY: parse PDB/mmCIF files and build ground-truth labels.

Nothing in this module is ever called by the sequence-only inference code
(predict.py).  Coordinates are used to (i) derive S2 chain sequences and
residue numbering, (ii) build training targets and (iii) evaluate predictions.

Label conventions (identical everywhere in the project):
  atom pair class   1 = inner       d <= 4.55 A
                    2 = transition  4.55 < d <= 4.75 A
                    0 = outside     d > 4.75 A
  residue pair      min heavy-atom distance over the two residues, same classes.
  Heavy atoms = canonical side-chain/backbone heavy atoms of the 20 standard
  residues (OXT and non-canonical atom names are ignored; MSE -> MET, SE -> SD).
  Same-residue pairs are excluded from residue-pair and inter-residue atom-pair
  labels; intra-residue atom pairs are stored separately (needed by MENV, whose
  only exclusion is the target functional group itself).
"""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .chemistry import (AA3_TO_1, ATOM_NAME_INDEX, CANONICAL_ATOMS, CANONICAL_ATOM_SETS, MODIFIED_TO_PARENT)
from .switching import R_INNER, R_OUTER

NUCLEOTIDES = {"A", "C", "G", "U", "T", "I", "DA", "DC", "DG", "DT", "DU", "DI", "N"}
WATER = {"HOH", "WAT", "DOD", "H2O"}


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"))
    return open(path, "r")


def parse_structure(path, structure_id="X"):
    from Bio.PDB import MMCIFParser, PDBParser
    path = Path(path)
    name = path.name.lower()
    with _open_text(path) as handle:
        if ".cif" in name:
            return MMCIFParser(QUIET=True).get_structure(structure_id, handle)
        return PDBParser(QUIET=True).get_structure(structure_id, handle)


def read_seqres(path):
    """Best-effort SEQRES / entity sequences keyed by chain ID (may be empty)."""
    from Bio import SeqIO
    path = Path(path)
    fmt = "cif-seqres" if ".cif" in path.name.lower() else "pdb-seqres"
    out = {}
    try:
        with _open_text(path) as h:
            for rec in SeqIO.parse(h, fmt):
                chain = rec.annotations.get("chain") or rec.id.split(":")[-1]
                out[str(chain)] = str(rec.seq).replace("X", "X")
    except Exception:
        pass
    return out


def _is_hydrogen(atom) -> bool:
    el = (getattr(atom, "element", "") or "").strip().upper()
    nm = atom.get_name().strip().upper()
    if el in {"H", "D"}:
        return True
    if el == "" and (nm.startswith("H") or (len(nm) > 1 and nm[0].isdigit() and nm[1] == "H")):
        return True
    return False


def extract_protein_chains(structure, pdb_id):
    """Return one record per chain of the FIRST model that has >=1 standard residue.

    Each record: chain_id, observed_sequence, residues (list of dicts with aa,
    resnum, icode, resname, modified, atoms{name: xyz}), and audit counters.
    """
    model = next(structure.get_models())
    records = []
    for chain in model:
        residues = []
        audit = dict(n_nonstandard=0, n_nucleotide=0, n_modified_mapped=0, n_altloc_atoms=0,
                     n_noncanonical_atom_names=0, n_oxt=0, n_hetero_standard=0, n_empty_residues=0)
        nonstd_names = set()
        for res in chain:
            het, resnum, icode = res.id
            name = res.get_resname().strip().upper()
            if name in WATER or het == "W":
                continue
            rename = {}
            modified = False
            if name in AA3_TO_1 and het == " ":
                aa = AA3_TO_1[name]
            elif name in MODIFIED_TO_PARENT:
                parent, rename = MODIFIED_TO_PARENT[name]
                aa = AA3_TO_1[parent]
                modified = True
                audit["n_modified_mapped"] += 1
            else:
                if name in NUCLEOTIDES:
                    audit["n_nucleotide"] += 1
                elif name in AA3_TO_1:
                    audit["n_hetero_standard"] += 1
                else:
                    audit["n_nonstandard"] += 1
                    nonstd_names.add(name)
                continue
            allowed = CANONICAL_ATOM_SETS[aa]
            atoms = {}
            for atom in res.get_atoms():
                if _is_hydrogen(atom):
                    continue
                an = atom.get_name().strip().upper()
                an = rename.get(an, an)
                if an == "OXT":
                    audit["n_oxt"] += 1
                    continue
                if an not in allowed:
                    audit["n_noncanonical_atom_names"] += 1
                    continue
                xyz = np.asarray(atom.get_coord(), dtype=np.float64)
                if not np.isfinite(xyz).all():
                    continue
                if atom.is_disordered():
                    audit["n_altloc_atoms"] += 1
                atoms[an] = xyz
            if not atoms:
                audit["n_empty_residues"] += 1
                continue
            residues.append(dict(aa=aa, resnum=int(resnum), icode=(icode or " ").strip(),
                                 resname=name, modified=modified, atoms=atoms))
        if not residues:
            continue
        seq = "".join(r["aa"] for r in residues)
        rec = dict(pdb_id=pdb_id.upper(), chain_id=str(chain.id), observed_sequence=seq,
                   residues=residues, nonstandard_names=";".join(sorted(nonstd_names)), **audit)
        records.append(rec)
    return records


def align_reference_to_observed(reference: str, observed: str):
    """Map reference positions -> observed residue indices.

    Fast path: identical strings.  Otherwise global alignment with free end gaps,
    NO substitutions allowed, and a unique optimal alignment required
    (conservative; ambiguous chains are excluded from evaluation, not guessed).
    Returns (pairs [(ref_idx, obs_idx), ...] or None, status).
    """
    if reference == observed:
        return [(i, i) for i in range(len(reference))], "identical"
    from Bio.Align import PairwiseAligner
    al = PairwiseAligner()
    al.mode = "global"
    al.match_score = 2
    al.mismatch_score = -5
    al.open_gap_score = -8
    al.extend_gap_score = -0.5
    al.end_insertion_score = 0
    al.end_deletion_score = 0
    try:
        alns = al.align(reference, observed)
        try:
            n = len(alns)
        except OverflowError:
            return None, "ambiguous_alignment"
        if n != 1:
            return None, "ambiguous_alignment"
        aln = alns[0]
    except Exception as exc:  # pragma: no cover
        return None, f"alignment_error:{type(exc).__name__}"
    ref_idx, obs_idx = aln.indices
    pairs = []
    for a, b in zip(ref_idx, obs_idx):
        if a >= 0 and b >= 0:
            if reference[int(a)] != observed[int(b)]:
                return None, "sequence_mismatch"
            pairs.append((int(a), int(b)))
    if not pairs:
        return None, "no_aligned_residues"
    return pairs, "aligned"


def chain_label_arrays(record, reference_sequence: str, mapping):
    """Build per-chain label arrays on the REFERENCE (model input) sequence."""
    L = len(reference_sequence)
    observed = np.zeros(L, dtype=bool)
    resnum = np.full(L, -99999, dtype=np.int32)
    icode = np.full(L, "", dtype="U1")
    seq_idx, codes, names, coords = [], [], [], []
    for ref_i, obs_i in mapping:
        r = record["residues"][obs_i]
        observed[ref_i] = True
        resnum[ref_i] = r["resnum"]
        icode[ref_i] = r["icode"]
        order = CANONICAL_ATOMS[r["aa"]]
        for an in sorted(r["atoms"], key=order.index):
            seq_idx.append(ref_i)
            codes.append(ATOM_NAME_INDEX[an])
            names.append(an)
            coords.append(r["atoms"][an])
    seq_idx = np.asarray(seq_idx, dtype=np.int32)
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    out = dict(sequence=np.asarray(reference_sequence), L=np.int32(L), observed_res=observed,
               pdb_resnum=resnum, pdb_icode=icode, atom_seq_idx=seq_idx,
               atom_vocab_code=np.asarray(codes, dtype=np.int16), atom_name=np.asarray(names, dtype="U4"),
               coords_LABEL_ONLY=coords.astype(np.float32))
    out.update(atom_pair_labels(coords, seq_idx, L))
    out["n_atoms_per_res"] = np.bincount(seq_idx, minlength=L).astype(np.int16) if len(seq_idx) else np.zeros(L, np.int16)
    return out


def atom_pair_labels(coords: np.ndarray, seq_idx: np.ndarray, L: int, r_out: float = R_OUTER):
    """All atom pairs with d <= r_out via KD-tree; exact float64 distances.

    Returns inter-residue pairs (i<j atom indices, residue(i) < residue(j)) with
    distances, intra-residue pairs with distances, and the per-residue-pair
    minimum distance (sparse, only pairs with min <= r_out).
    """
    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float32)
    if len(coords) < 2:
        return dict(pair_i=empty_i, pair_j=empty_i, pair_d=empty_f, intra_i=empty_i, intra_j=empty_i,
                    intra_d=empty_f, res_keys=np.empty(0, np.int64), res_min_d=empty_f)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=r_out + 1e-6, output_type="ndarray").astype(np.int64)
    if len(pairs) == 0:
        pairs = np.empty((0, 2), dtype=np.int64)
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    keep = d <= r_out
    pairs, d = pairs[keep], d[keep]
    ri, rj = seq_idx[pairs[:, 0]], seq_idx[pairs[:, 1]]
    intra = ri == rj
    ip, idd = pairs[intra], d[intra]
    ep, ed = pairs[~intra], d[~intra]
    eri, erj = seq_idx[ep[:, 0]], seq_idx[ep[:, 1]]
    swap = eri > erj
    ep[swap] = ep[swap][:, ::-1]
    eri, erj = np.minimum(eri, erj), np.maximum(eri, erj)
    order = np.lexsort((ep[:, 1], ep[:, 0]))
    ep, ed, eri, erj = ep[order], ed[order], eri[order], erj[order]
    keys = eri.astype(np.int64) * L + erj.astype(np.int64)
    if len(keys):
        o = np.argsort(keys, kind="stable")
        ks, ds = keys[o], ed[o]
        uniq, start = np.unique(ks, return_index=True)
        mins = np.minimum.reduceat(ds, start)
    else:
        uniq, mins = np.empty(0, np.int64), np.empty(0)
    return dict(pair_i=ep[:, 0].astype(np.int32), pair_j=ep[:, 1].astype(np.int32), pair_d=ed.astype(np.float32),
                intra_i=ip[:, 0].astype(np.int32), intra_j=ip[:, 1].astype(np.int32), intra_d=idd.astype(np.float32),
                res_keys=uniq.astype(np.int64), res_min_d=mins.astype(np.float32))


def residue_pair_classes(pi, pj, L, res_keys, res_min_d, r_in=R_INNER, r_out=R_OUTER):
    """Class (0/1/2) and min distance (inf if > r_out) for residue pairs (pi<pj)."""
    keys = pi.astype(np.int64) * L + pj.astype(np.int64)
    pos = np.searchsorted(res_keys, keys)
    pos_c = np.clip(pos, 0, max(len(res_keys) - 1, 0))
    hit = (len(res_keys) > 0) & (res_keys[pos_c] == keys) if len(res_keys) else np.zeros(len(keys), bool)
    mind = np.full(len(keys), np.inf, dtype=np.float32)
    if len(res_keys):
        mind[hit] = res_min_d[pos_c[hit]]
    cls = np.zeros(len(keys), dtype=np.int8)
    cls[mind <= r_in] = 1
    cls[(mind > r_in) & (mind <= r_out)] = 2
    return cls, mind


def interchain_contact_counts(records, r_out: float = R_OUTER, r_in: float = R_INNER):
    """Structural interchain heavy-atom contact counts between protein chains of one
    PDB entry (documentation of what an intrachain-only predictor cannot see)."""
    xyz, lab = [], []
    for k, rec in enumerate(records):
        for r in rec["residues"]:
            for a in r["atoms"].values():
                xyz.append(a)
                lab.append(k)
    if len(records) < 2 or len(xyz) < 2:
        return dict(interchain_pairs_inner=0, interchain_pairs_transition=0)
    xyz = np.asarray(xyz)
    lab = np.asarray(lab)
    pairs = cKDTree(xyz).query_pairs(r=r_out + 1e-6, output_type="ndarray")
    if len(pairs) == 0:
        return dict(interchain_pairs_inner=0, interchain_pairs_transition=0)
    pairs = pairs[lab[pairs[:, 0]] != lab[pairs[:, 1]]]
    d = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
    return dict(interchain_pairs_inner=int((d <= r_in).sum()),
                interchain_pairs_transition=int(((d > r_in) & (d <= r_out)).sum()))
