"""Load the ACTUAL (structure-based MENV) rHpy values and align them to the S4 FASTA sequences.

Accepted inputs (path = one file or a folder; files may be .csv, .csv.gz, .tsv, .txt, .parquet, .menv, .out):
  1. One table for all chains with an entry column (e.g. entry / chain_uid / id, or pdb_id + chain).
  2. One file per chain (the chain id, e.g. 12CA_A, is taken from a column or from the file name).
  3. The raw MENV Fortran output (resfsa.f, unit 30; no header, comma separated):
         PCOD, residue number, residue name, group no. in residue, group code, BF, Hpy_p, tHpy, rHpy
Column names are matched case-insensitively against the aliases below; set ACTUAL_RHPY_COLUMNS in the config
(e.g. {"rhpy": "rHpy_value", "resnum": "res_no"}) if your names differ.

Alignment.  MENV numbers residues of the STRUCTURE (often renumbered 1..N).  Residues are mapped to FASTA
positions by (1) a position column if it reproduces the FASTA residue names (>= 98 %), else (2) a global
alignment of the residue-name sequence to the FASTA sequence.  Groups are matched by (FASTA position, group index
within the residue); the group index is taken from a column, or enumerated in file order within each residue.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import menv_tables as MT

ALIASES = {
    "entry": ["entry", "chain_uid", "entry_id", "id", "pdb_chain", "chainuid"],
    "pdb_id": ["pdb_id", "pdb", "pdbid", "pcod", "pdb_code"],
    "chain": ["chain", "chain_id", "chainid", "auth_chain"],
    "fasta_pos": ["fasta_pos", "fasta_position", "seqpos", "seq_pos", "seqpos1", "res_seqpos1", "fasta_index",
                  "position", "seq_index", "fasta_resnum", "res_idx1"],
    "fasta_pos0": ["res_idx0", "fasta_pos0", "seq_idx0", "idx0"],
    "resnum": ["resnum", "res_num", "residue_number", "resid", "res_id", "lres", "res_no", "resno", "resseq",
               "residue_no", "pdb_resnum", "residue_index", "res_index"],
    "resname": ["resname", "res_name", "residue_name", "residue", "aa", "res_aa", "restype", "amino_acid", "resn"],
    "group_index": ["group_index", "group_no", "grp", "llgr", "group_number", "grp_no", "group_idx", "fg_index",
                    "group"],
    "group_code": ["group_code", "gtyp", "group_type", "grp_type", "fg", "functional_group", "group_name", "type"],
    "rhpy": ["rhpy", "frf", "rhpy1", "r_hpy", "rhpy_value", "rhpy_actual", "actual_rhpy"],
    "bf": ["bf", "fb", "buried_fraction", "zeta", "buried"],
    "hpyp": ["hpyp", "hpy_p", "hpya", "hpy_a", "rkrh", "hpy_protein"],
    "thpy": ["thpy", "t_hpy", "trf", "total_hpy"],
    "hpys": ["hpys", "hpy_s", "smenv", "hpy_solvent"],
}
MENV_RAW_COLUMNS = ["pdb_id", "resnum", "resname", "group_index", "group_code", "bf", "hpyp", "thpy", "rhpy"]
ENTRY_RE = re.compile(r"([0-9][A-Za-z0-9]{3})[_\-\.]([A-Za-z0-9]{1,4})")


def _norm(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def _read_any(path):
    p = Path(path)
    name = p.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(p)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(p)
    sep = "\t" if name.endswith((".tsv", ".tsv.gz")) else None
    df = pd.read_csv(p, sep=sep, engine="python", skipinitialspace=True)
    # header-less MENV output: the first "column name" is a 4-character PDB code
    if df.shape[1] == 9 and re.fullmatch(r"[0-9A-Za-z]{4}", str(df.columns[0]).strip()):
        df = pd.read_csv(p, header=None, sep=",", engine="python", skipinitialspace=True)
    if all(isinstance(c, (int, np.integer)) for c in df.columns):
        if df.shape[1] == 9:
            df.columns = MENV_RAW_COLUMNS
        else:
            raise ValueError(f"{p.name}: no header and not the 9-column MENV format ({df.shape[1]} columns)")
    return df


def standardize(df, overrides=None, entry_hint=None):
    """Rename columns to the standard names (entry, resnum, resname, group_index, group_code, rhpy, bf, hpyp, ...)."""
    overrides = dict(overrides or {})
    norm = {_norm(c): c for c in df.columns}
    ren = {}
    for std, names in ALIASES.items():
        if std in overrides:
            if overrides[std] not in df.columns:
                raise KeyError(f"ACTUAL_RHPY_COLUMNS[{std!r}] = {overrides[std]!r} is not a column: {list(df.columns)}")
            ren[overrides[std]] = std
            continue
        for n in names:
            if _norm(n) in norm and norm[_norm(n)] not in ren:
                ren[norm[_norm(n)]] = std
                break
    out = df.rename(columns=ren)
    out = out.loc[:, ~out.columns.duplicated()]
    if "rhpy" not in out:
        raise KeyError(f"no rHpy column found among {list(df.columns)}; set ACTUAL_RHPY_COLUMNS={{'rhpy': '<name>'}}")
    if "entry" not in out:
        if "pdb_id" in out and "chain" in out:
            out["entry"] = out.pdb_id.astype(str).str.strip().str.upper() + "_" + out.chain.astype(str).str.strip()
        elif entry_hint:
            out["entry"] = entry_hint
        else:
            raise KeyError("cannot tell which chain the rows belong to: no entry / chain_uid / (pdb_id + chain) column "
                           "and no chain id in the file name")
    for c in ("resname", "group_code"):
        if c in out:
            out[c] = out[c].astype(str).str.strip().str.upper()
    for c in ("rhpy", "bf", "hpyp", "thpy", "hpys"):
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def entry_from_filename(path):
    m = ENTRY_RE.search(Path(path).name)
    return f"{m.group(1).upper()}_{m.group(2)}" if m else None


def find_files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    pats = ("*.csv", "*.csv.gz", "*.tsv", "*.txt", "*.parquet", "*.menv", "*.out", "*.xlsx")
    files = sorted({f for pat in pats for f in p.rglob(pat)})
    return [f for f in files if "summary" not in f.name.lower() and not f.name.startswith(".")]


def load_actual(path, overrides=None, entries=None, log=print, max_files=None):
    """All actual rows, standardized (no FASTA alignment yet)."""
    files = find_files(path)
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"no actual rHpy files under {path}")
    frames, bad = [], []
    want = set(entries) if entries is not None else None
    for f in files:
        hint = entry_from_filename(f)
        if want is not None and hint is not None and len(files) > 1 and hint not in want:
            continue
        try:
            df = standardize(_read_any(f), overrides, entry_hint=hint)
        except Exception as exc:          # noqa: BLE001
            bad.append((f.name, f"{type(exc).__name__}: {exc}"))
            continue
        df["source_file"] = f.name
        frames.append(df)
    if bad:
        log(f"actual rHpy: {len(bad)} file(s) could not be read, e.g. {bad[:3]}")
    if not frames:
        raise ValueError(f"no readable actual rHpy file under {path}; first errors: {bad[:3]}")
    out = pd.concat(frames, ignore_index=True)
    if want is not None:
        out = out[out.entry.isin(want)]
    log(f"actual rHpy: {len(out):,} group rows, {out.entry.nunique():,} chains from {len(frames)} file(s); "
        f"columns {sorted(c for c in out.columns if c in ALIASES)}")
    return out


def _to_one_letter(names):
    out = []
    for n in names:
        n = str(n).strip().upper()
        out.append(MT.THREE_TO_ONE.get(n, n if len(n) == 1 else "X"))
    return "".join(out)


def _align(obs, ref):
    """obs index -> ref index (or -1) by global alignment (free end gaps)."""
    from Bio import Align
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score, al.mismatch_score = 2, -1
    al.open_gap_score, al.extend_gap_score = -4, -0.5
    try:
        al.end_insertion_score = al.end_deletion_score = 0
    except AttributeError:                      # older Biopython
        al.target_end_gap_score = al.query_end_gap_score = 0
    a = al.align(ref, obs)[0]
    m = np.full(len(obs), -1, dtype=np.int64)
    for (rs, re_), (os_, oe) in zip(*a.aligned):
        for k in range(re_ - rs):
            m[os_ + k] = rs + k
    return m


def align_entry(df, sequence):
    """Adds res_idx0 (FASTA 0-based) and group_index to the rows of ONE chain; returns (df, info)."""
    df = df.copy()
    L = len(sequence)
    info = dict(n_rows=len(df), method=None, identity=np.nan)
    # residue key in file order
    if "fasta_pos0" in df:
        key = df.fasta_pos0
    elif "fasta_pos" in df:
        key = df.fasta_pos
    elif "resnum" in df:
        key = df.resnum
    else:                                   # rows already one per group, in order: residues change with group code AM/AP
        raise KeyError("no residue number / position column")
    key = key.astype(str).str.strip()
    order = pd.unique(key)
    rank = pd.Series(np.arange(len(order)), index=order)
    df["_res_rank"] = key.map(rank).to_numpy()
    names = df.groupby("_res_rank", sort=True).resname.first() if "resname" in df else None
    obs = _to_one_letter(names.to_numpy()) if names is not None else None
    mapping = None
    # (1) direct position columns
    for col, off in (("fasta_pos0", 0), ("fasta_pos", 1)):
        if col in df and mapping is None:
            pos = pd.to_numeric(df.groupby("_res_rank", sort=True)[col].first(), errors="coerce").to_numpy() - off
            ok = (pos >= 0) & (pos < L)
            if ok.mean() > 0.98:
                ident = np.mean([sequence[int(p)] == o for p, o, k in zip(pos, obs or "", ok) if k]) if obs else 1.0
                if ident >= 0.98:
                    mapping, info["method"], info["identity"] = np.where(ok, pos, -1).astype(np.int64), col, ident
    # (2) same length and identical names -> identity mapping, else alignment
    if mapping is None:
        if obs is None:
            raise KeyError("no residue name column: cannot align the actual rHpy residues to the FASTA sequence")
        if len(obs) == L and np.mean([a == b for a, b in zip(obs, sequence)]) >= 0.98:
            mapping, info["method"] = np.arange(L), "same_order"
        else:
            mapping, info["method"] = _align(obs, sequence), "alignment"
        ok = mapping >= 0
        info["identity"] = float(np.mean([sequence[m] == o for m, o in zip(mapping[ok], np.array(list(obs))[ok])])) \
            if ok.any() else 0.0
    df["res_idx0"] = mapping[df._res_rank.to_numpy()]
    if "group_index" not in df or df.group_index.isna().all():
        df["group_index"] = df.groupby("_res_rank").cumcount() + 1
        info["group_index"] = "enumerated_in_file_order"
    else:
        df["group_index"] = pd.to_numeric(df.group_index, errors="coerce")
        info["group_index"] = "column"
    df["res_aa_actual"] = df._res_rank.map(dict(enumerate(obs))) if obs else None
    info["n_unmapped_rows"] = int((df.res_idx0 < 0).sum())
    return df.drop(columns=["_res_rank"]), info


def align_all(actual, sequences, log=print):
    """sequences: {entry: FASTA sequence}.  Returns (aligned rows with res_idx0 >= 0, per-entry info DataFrame)."""
    frames, infos = [], []
    for e, g in actual.groupby("entry", sort=False):
        seq = sequences.get(e)
        if seq is None:
            infos.append(dict(entry=e, status="not_in_s4_fasta", n_rows=len(g)))
            continue
        try:
            a, info = align_entry(g, seq)
            infos.append(dict(entry=e, status="ok", **info))
            frames.append(a[a.res_idx0 >= 0])
        except Exception as exc:          # noqa: BLE001
            infos.append(dict(entry=e, status=f"failed: {exc}", n_rows=len(g)))
    info = pd.DataFrame(infos)
    if len(info):
        log(f"actual rHpy alignment: {info.status.value_counts().to_dict()}; methods "
            f"{info.get('method', pd.Series(dtype=str)).value_counts().to_dict()}")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), info
