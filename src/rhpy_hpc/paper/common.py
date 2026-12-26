"""Shared helpers for the paper experiments: the evaluation table, sequence features, grouped CV folds,
pairwise sequence identity, result writing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

AA = "ACDEFGHIKLMNPQRSTVWY"
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9,
          F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
CHARGE = dict(K=1, R=1, H=0.1, D=-1, E=-1)
KEY = ["chain_uid", "res_idx0", "group_index"]
TARGET = "rhpy_actual"
PIPELINE = "rhpy"                       # the deployable sequence-only pipeline (headline)


# ----------------------------------------------------------------------------------------------------------
# evaluation table
# ----------------------------------------------------------------------------------------------------------

EVAL_COLUMNS = None      # all columns of the merged table


def eval_table(c, columns=None):
    """The merged predicted-vs-actual table (one row per functional group with an actual value).
    String columns become categoricals and floats float32 where safe, so millions of rows stay small."""
    p = c.root / "rhpy_comparison" / "merged_predicted_vs_actual.parquet"
    if not p.exists():
        raise FileNotFoundError("rhpy_comparison/merged_predicted_vs_actual.parquet missing: run compare_rhpy first")
    m = pd.read_parquet(p, columns=columns)
    m = m[np.isfinite(m[TARGET].to_numpy(np.float64))].reset_index(drop=True)
    for col in ("chain_uid", "pdb_id", "chain_id", "group_code", "res_aa", "group_code_actual", "res_aa_actual",
                "rsa_status"):
        if col in m and not isinstance(m[col].dtype, pd.CategoricalDtype):
            m[col] = m[col].astype(str).astype("category")
    m["res_idx0"] = m.res_idx0.astype(np.int32)
    m["group_index"] = m.group_index.astype(np.int16)
    m["length"] = m.chain_uid.map(c.K.lengths).astype(np.int32)
    return m


def method_store(c):
    """derived/paper_method_predictions.parquet: KEY columns + every method's prediction (one row per group)."""
    return c.root / "derived" / "paper_method_predictions.parquet"


def map_chain(m, mapping, default=np.nan):
    """Per-row value of a per-chain mapping (works on the categorical chain_uid without building strings)."""
    cu = m.chain_uid
    if isinstance(cu.dtype, pd.CategoricalDtype):
        vals = pd.Series(cu.cat.categories).map(mapping)
        vals = vals.where(vals.notna(), default).to_numpy()
        return vals[cu.cat.codes.to_numpy()]
    return cu.map(mapping).where(lambda v: v.notna(), default).to_numpy()


def _keys_equal(a, b):
    if len(a) != len(b):
        return False
    h = lambda d: pd.util.hash_pandas_object(pd.DataFrame({"u": d["chain_uid"].astype(str) if not isinstance(   # noqa
        d["chain_uid"].dtype, pd.CategoricalDtype) else d["chain_uid"], "i": np.asarray(d["res_idx0"], np.int64),
        "g": np.asarray(d["group_index"], np.int64)}), index=False).to_numpy()
    return bool(np.array_equal(h(a), h(b)))


def add_methods(c, m, cols, meta):
    """Store prediction columns of every method, row-aligned with eval_table() (KEY columns kept to verify)."""
    p = method_store(c)
    if p.exists():
        old = pd.read_parquet(p)
        if not _keys_equal(old, m):
            old = m[KEY].copy()
    else:
        old = m[KEY].copy()
    for col in cols:
        old[col] = m[col].to_numpy()
    old.to_parquet(p, index=False)
    mp = p.with_suffix(".methods.json")
    d = json.loads(mp.read_text()) if mp.exists() else {}
    d.update(meta)
    mp.write_text(json.dumps(d, indent=1))


def load_methods(c, m):
    p = method_store(c)
    if not p.exists():
        return m, {}
    st = pd.read_parquet(p)
    meta = json.loads(p.with_suffix(".methods.json").read_text()) if p.with_suffix(".methods.json").exists() else {}
    if not _keys_equal(st, m):
        c.log("WARNING: method store does not match the evaluation table (re-run exp1/exp3)")
        return m, meta
    for col in st.columns:
        if col not in KEY and col not in m.columns:
            m[col] = st[col].to_numpy()
    return m, meta


def out_dir(c, name):
    d = c.results / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_readme(d, title, lines):
    Path(d, "README.md").write_text(f"# {title}\n\n" + "\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------------------
# sequence features (no structure, no labels)
# ----------------------------------------------------------------------------------------------------------

def _win(arr, w):
    """Mean over the window [i-w, i+w] (clipped at the ends) for every position; arr (L,) or (L, F)."""
    a = arr if arr.ndim == 2 else arr[:, None]
    L = len(a)
    cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
    i = np.arange(L)
    lo, hi = np.clip(i - w, 0, L), np.clip(i + w + 1, 0, L)
    out = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
    return out if arr.ndim == 2 else out[:, 0]


def residue_features(seq, rsa=None, window=7):
    """(L, F) sequence-derived features of every residue of one chain + their names."""
    L = len(seq)
    idx = np.array([AA.find(a) for a in seq])
    oh = np.zeros((L, 20))
    oh[np.arange(L)[idx >= 0], idx[idx >= 0]] = 1
    kd = np.array([KD.get(a, 0.0) for a in seq])
    ch = np.array([CHARGE.get(a, 0.0) for a in seq])
    i = np.arange(L)
    cols = [oh, _win(oh, window), (i / max(L - 1, 1))[:, None], np.minimum(i, 50)[:, None],
            np.minimum(L - 1 - i, 50)[:, None], np.full((L, 1), np.log(max(L, 1))), _win(kd, 3)[:, None],
            _win(kd, 7)[:, None], _win(kd, 15)[:, None], _win(ch, 7)[:, None]]
    names = ([f"aa_{a}" for a in AA] + [f"comp{window}_{a}" for a in AA] +
             ["rel_pos", "dist_N", "dist_C", "log_len", "kd_w3", "kd_w7", "kd_w15", "charge_w7"])
    if rsa is not None:
        r = np.clip(np.asarray(rsa, np.float64), 0, 1)
        cols += [r[:, None], _win(r, 3)[:, None], _win(r, 7)[:, None]]
        names += ["rsa_res", "rsa_w3", "rsa_w7"]
    return np.hstack(cols).astype(np.float32), names


def sequence_features(m, seqs, rsa_map=None, window=7):
    """Hand-crafted sequence features per functional-group row (aligned with m.index), computed chain by chain
    (vectorised).  seq set: amino acid, group type/index, position, length, local composition, hydropathy,
    charge, Hpy_s.  bf set: predicted RSA of the residue and its neighbourhood (the RSA the pipeline uses)."""
    names, X = None, None
    has_rsa = rsa_map is not None
    pos = m.res_idx0.to_numpy()
    for u, rows in m.groupby("chain_uid", observed=True, sort=False).indices.items():
        seq = seqs[u]
        rsa = None
        if has_rsa:
            rsa = rsa_map.get(u)
            if rsa is None or len(rsa) != len(seq):
                rsa = np.full(len(seq), np.nan)
        R, nm = residue_features(seq, rsa if has_rsa else None, window)
        if X is None:
            names = nm
            X = np.full((len(m), len(nm)), np.nan, np.float32)
        X[rows] = R[pos[rows]]
    F = pd.DataFrame(X, index=m.index, columns=names)
    for code in sorted(m.group_code.astype(str).unique()):
        F[f"grp_{code}"] = (m.group_code.astype(str) == code).to_numpy(np.float32)
    F["group_index"] = m.group_index.to_numpy(np.float32)
    F["hpy_s"] = m.hpy_s.to_numpy(np.float32)
    return F


SEQ_EXCLUDE_PREFIX = ("rsa_",)
NBR_COLS = ["hpya", "hpya_gauss", "hpya_redundant", "n_env_atoms", "n_env_inner", "n_env_strip"]
BF_COLS = ["rsa_res", "rsa_w3", "rsa_w7"]


def feature_sets(F, m):
    seq = [c for c in F.columns if not c.startswith(SEQ_EXCLUDE_PREFIX)]
    nbr = [c for c in NBR_COLS if c in m.columns]
    bf = [c for c in BF_COLS if c in F.columns]
    return seq, nbr, bf


def onehot_window(m, seqs, k=7):
    """(n, (2k+1)*21) one-hot sequence window for the rows of m (21st symbol = padding / non-canonical)."""
    X = np.zeros((len(m), (2 * k + 1) * 21), np.float32)
    pos = m.res_idx0.to_numpy()
    offs = np.arange(-k, k + 1)
    colbase = np.arange(2 * k + 1) * 21
    for u, rows in m.groupby("chain_uid", observed=True, sort=False).indices.items():
        s = seqs[u]
        code = np.array([AA.find(a) if AA.find(a) >= 0 else 20 for a in s] + [20])   # last = padding
        j = pos[rows][:, None] + offs[None, :]
        j = np.where((j >= 0) & (j < len(s)), j, len(s))
        X[rows[:, None], colbase[None, :] + code[j]] = 1
    return X


def sample_rows(mask, cap, seed):
    """Indices of at most `cap` rows where mask is True (uniform, seeded)."""
    idx = np.flatnonzero(mask)
    if cap and len(idx) > cap:
        idx = np.sort(np.random.default_rng(seed).choice(idx, int(cap), replace=False))
    return idx


def predict_chunked(model, X, chunk=1_000_000):
    return np.concatenate([model.predict(X[s: s + chunk]) for s in range(0, len(X), chunk)]) if len(X) else np.empty(0)


# ----------------------------------------------------------------------------------------------------------
# grouped CV folds: rows of one PDB entry or one 30 %-identity cluster are always in the same fold
# ----------------------------------------------------------------------------------------------------------

def cv_folds(m, chain_cluster, k=5, seed=0):
    chains = sorted(m.chain_uid.unique())
    parent = {u: u for u in chains}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    by_key = {}
    pdb = m.drop_duplicates("chain_uid").set_index("chain_uid").pdb_id.to_dict()
    for u in chains:
        for key in (("pdb", pdb[u]), ("clu", chain_cluster.get(u, u))):
            if key in by_key:
                union(u, by_key[key])
            else:
                by_key[key] = u
    comp = {u: find(u) for u in chains}
    sizes = m.groupby(m.chain_uid.map(comp)).size().sort_values(ascending=False)
    k = int(max(2, min(k, len(sizes))))
    rng = np.random.default_rng(seed)
    order = list(sizes.index)
    # largest components first, each into the currently smallest fold (ties broken at random)
    load = np.zeros(k)
    fold_of = {}
    for cmp_ in order:
        cand = np.flatnonzero(load == load.min())
        f = int(rng.choice(cand))
        fold_of[cmp_] = f
        load[f] += sizes[cmp_]
    return m.chain_uid.map(comp).map(fold_of).to_numpy(), comp, k


# ----------------------------------------------------------------------------------------------------------
# pairwise sequence identity (Biopython local alignment, BLOSUM62) -- used for small sets and as the
# MMseqs2 fallback
# ----------------------------------------------------------------------------------------------------------

def _aligner():
    from Bio import Align
    from Bio.Align import substitution_matrices
    al = Align.PairwiseAligner()
    al.mode = "local"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score = -11, -1
    return al


def identity(a, b, al=None):
    """(identity over aligned columns, coverage of a, coverage of b) of the best local alignment."""
    al = al or _aligner()
    try:
        aln = al.align(a, b)[0]
    except Exception:
        return 0.0, 0.0, 0.0
    ia, ib = aln.aligned
    if len(ia) == 0:
        return 0.0, 0.0, 0.0
    match = cols = 0
    prev = None
    for (s1, e1), (s2, e2) in zip(ia, ib):
        s1, e1, s2, e2 = int(s1), int(e1), int(s2), int(e2)
        seg = e1 - s1
        match += sum(1 for k in range(seg) if a[s1 + k] == b[s2 + k])
        cols += seg
        if prev is not None:                       # gap columns between aligned blocks
            cols += (s1 - prev[0]) + (s2 - prev[1])
        prev = (e1, e2)
    span_a = int(ia[-1][1] - ia[0][0])
    span_b = int(ib[-1][1] - ib[0][0])
    if cols == 0:
        return 0.0, 0.0, 0.0
    return match / cols, span_a / max(len(a), 1), span_b / max(len(b), 1)


def kmer_set(s, k=3):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def _job(args):
    qname, q, cands = args
    al = _aligner()
    out = []
    for tname, t in cands:
        idn, ca, cb = identity(q, t, al)
        out.append((qname, tname, idn, ca, cb))
    return out


def all_vs_all_identity(queries, targets, top_k=200, workers=1, k=3):
    """queries/targets: list of (name, seq).  Each query is aligned to its top_k targets by shared k-mers.
    Returns DataFrame(query, target, identity, qcov, tcov)."""
    from collections import Counter, defaultdict
    index = defaultdict(list)
    tseq = dict(targets)
    for n, s in targets:
        for km in kmer_set(s, k):
            index[km].append(n)
    jobs = []
    for qn, q in queries:
        cnt = Counter()
        for km in kmer_set(q, k):
            lst = index.get(km)
            if lst and len(lst) < 5000:
                cnt.update(lst)
        cand = [t for t, _ in cnt.most_common(top_k) if t != qn]
        jobs.append((qn, q, [(t, tseq[t]) for t in cand]))
    rows = []
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_job, jobs, chunksize=1):
                rows.extend(r)
    else:
        for j in jobs:
            rows.extend(_job(j))
    return pd.DataFrame(rows, columns=["query", "target", "identity", "qcov", "tcov"])


def cluster_by_identity(items, threshold=0.3, coverage=0.5, workers=1):
    """Single-linkage clusters of (name, seq) items at >= threshold identity with >= coverage on both."""
    pairs = all_vs_all_identity(items, items, top_k=len(items), workers=workers)
    parent = {n: n for n, _ in items}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    ok = pairs[(pairs.identity >= threshold) & (pairs.qcov >= coverage) & (pairs.tcov >= coverage)]
    for r in ok.itertuples():
        a, b = find(r.query), find(r.target)
        if a != b:
            parent[a] = b
    return {n: find(n) for n, _ in items}, pairs


def cluster_sequences(c, items, threshold=0.3, coverage=0.5, log=print):
    """30 %-identity clusters of (name, seq) items: MMseqs2 easy-cluster (same parameters as the S2 split), or,
    without MMseqs2, single linkage on Biopython alignments of the top-50 k-mer candidates."""
    from rhpy_seq import datasets
    exe = datasets.ensure_mmseqs(cache_dir=c.root / "checkpoints" / "bin", log=log)
    if exe:
        clu = datasets.mmseqs_cluster(exe, items, c.root / "checkpoints" / "mmseqs_eval", threshold, coverage,
                                      threads=n_workers(), log=log)
        return clu, f"mmseqs2 easy-cluster --min-seq-id {threshold} -c {coverage}"
    pairs = all_vs_all_identity(items, items, top_k=50, workers=n_workers())
    parent = {n: n for n, _ in items}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    ok = pairs[(pairs.identity >= threshold) & (pairs.qcov >= coverage) & (pairs.tcov >= coverage)]
    for r in ok.itertuples():
        a, b = find(r.query), find(r.target)
        if a != b:
            parent[a] = b
    return {n: find(n) for n, _ in items}, "Biopython single linkage on top-50 k-mer candidates (no MMseqs2)"


def n_workers():
    import os
    for k in ("SLURM_CPUS_PER_TASK", "PBS_NCPUS", "NCPUS", "OMP_NUM_THREADS"):
        if os.environ.get(k):
            try:
                return max(1, int(os.environ[k]))
            except ValueError:
                pass
    return max(1, (os.cpu_count() or 2))
