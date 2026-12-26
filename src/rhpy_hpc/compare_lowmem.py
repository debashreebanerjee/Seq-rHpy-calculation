"""K11 (predicted vs actual rHpy) rewritten to run in bounded memory, also when EVERY S4 chain has actual values.

Why the old K11 needed ~30 GB on Kaggle
  * menv_results.json was loaded with json.load (a multi-GB nested JSON becomes many GB of Python objects);
  * kaggle_stages.load_predicted_groups() concatenated File G of every predicted chain (~15,000 chains x ~600
    groups = ~9 million rows x 23 columns, several of them Python strings), merged the oracle table into it (a
    second full copy) and merge_predicted_actual() copied it again -- all before anything was compared.

What this module does instead
  1. menv_results.json is STREAMED (ijson) protein by protein into a compact parquet table
     (derived/actual_rhpy/menv_actual_rhpy.parquet); its chain identifiers alone are cached for planning.
  2. The comparison runs PART BY PART (the same 500-chain parts as File G): read one File G part (needed columns
     only), read only the actual rows of that part's chains (pyarrow row filter), align them to the FASTA,
     merge, attach the oracle part, shrink dtypes (categoricals / float32), append.  Nothing ever holds the raw
     JSON, a second copy of File G, or Python-string columns.
  3. The oracle (true contacts) is computed part by part as well (labels of 500 chains at a time).
  4. The unchanged scoring code (rhpy_compare.compare / figures) runs once on the compact merged table.
  Peak memory is roughly 1-2 GB per million compared functional groups.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rhpy_seq import actual_rhpy as AR
from rhpy_seq import kaggle_stages as KS
from rhpy_seq import rhpy_compare as RCMP
from rhpy_seq import rhpy_compute as RC
from rhpy_seq.io_utils import atomic_to_parquet, atomic_write_json, peak_rss_gb, safe_name, atomic_to_csv

CMP = "rhpy_comparison"
ORACLE_DIR = "s4_rhpy/oracle_eval_parts"
ACTUAL_SCHEMA = [("chain_uid", "string"), ("pdb_id", "string"), ("chain", "string"), ("fasta_pos", "int32"),
                 ("pdb_resseq", "string"), ("resname", "string"), ("aa", "string"), ("group_no", "int16"),
                 ("group_code", "string"), ("bf", "float64"), ("rhpy", "float64"), ("rfhp_protein", "float64"),
                 ("rfht_total", "float64")]


# ----------------------------------------------------------------------------------------------------------
# actual rHpy: streaming JSON readers
# ----------------------------------------------------------------------------------------------------------

def _iter_proteins(json_path, log=print):
    """Yield (chain_uid, protein dict) from {"proteins": {...}} without loading the whole file."""
    try:
        import ijson
    except ImportError:
        log("WARNING: python package 'ijson' missing -> menv_results.json is loaded at once (needs RAM ~5-10x the "
            "file size). Install it: conda install -c conda-forge ijson")
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "proteins" not in data:
            raise ValueError(f"{json_path}: no top-level 'proteins' object (expected the MENV results JSON)")
        yield from data["proteins"].items()
        return
    with open(json_path, "rb") as f:
        n = 0
        for k, v in ijson.kvitems(f, "proteins", use_float=True):
            n += 1
            yield k, v
    if n == 0:
        raise ValueError(f"{json_path}: no entries under a top-level 'proteins' object (expected the MENV JSON)")


def scan_chain_ids(json_path, cache_path, log=print):
    """Chain identifiers present in menv_results.json (cached). Only the keys are kept -- no actual values."""
    cache_path = Path(cache_path)
    st = Path(json_path).stat()
    if cache_path.exists():
        d = json.loads(cache_path.read_text())
        if d.get("size") == st.st_size and d.get("mtime") == int(st.st_mtime):
            return d["chains"]
    t0 = time.time()
    try:
        import ijson
        keys = []
        with open(json_path, "rb") as f:
            for prefix, event, value in ijson.parse(f):
                if prefix == "proteins" and event == "map_key":
                    keys.append(str(value))
    except ImportError:
        keys = [k for k, _ in _iter_proteins(json_path, log)]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(dict(size=st.st_size, mtime=int(st.st_mtime), chains=keys,
                                          note="chain identifiers only; no actual rHpy values")))
    log(f"menv_results.json: {len(keys)} chain entries (identifiers scanned in {time.time() - t0:.0f}s)")
    return keys


def flatten_menv_json(json_path, out_parquet, log=print, batch_rows=500_000):
    """Stream the nested MENV JSON into a flat parquet table, one row per functional group (never clipped)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out_parquet = Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_parquet.with_name(out_parquet.name + ".tmp")
    schema = pa.schema([(n, getattr(pa, t)()) for n, t in ACTUAL_SCHEMA])
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    buf = {n: [] for n, _ in ACTUAL_SCHEMA}
    n_rows = n_chains = n_bad = 0
    t0 = time.time()

    def flush():
        nonlocal buf
        if not buf["chain_uid"]:
            return
        df = pd.DataFrame(buf)
        for n, t in ACTUAL_SCHEMA:
            if t.startswith(("int", "float")):
                df[n] = pd.to_numeric(df[n], errors="coerce")
        bad = df[["fasta_pos", "group_no", "rhpy"]].isna().any(axis=1)
        nonlocal n_bad
        n_bad += int(bad.sum())
        df = df[~bad]
        df["fasta_pos"] = df.fasta_pos.astype("int32")
        df["group_no"] = df.group_no.astype("int16")
        for n, t in ACTUAL_SCHEMA:
            if t == "string":
                df[n] = df[n].astype(str)
        writer.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False))
        buf = {n: [] for n, _ in ACTUAL_SCHEMA}

    for chain_uid, protein in _iter_proteins(json_path, log):
        n_chains += 1
        pdb_id = str(protein.get("pdb_id", "")).upper()
        chain = str(protein.get("chain", ""))
        for residue in protein.get("residues", []) or []:
            for group in residue.get("groups", []) or []:
                for k, v in (("chain_uid", str(chain_uid)), ("pdb_id", pdb_id), ("chain", chain),
                             ("fasta_pos", residue.get("fasta_pos")), ("pdb_resseq", residue.get("pdb_resseq")),
                             ("resname", residue.get("resname")), ("aa", residue.get("aa")),
                             ("group_no", group.get("group_no")), ("group_code", group.get("group_type")),
                             ("bf", group.get("buried_fraction")), ("rhpy", group.get("rhpy")),
                             ("rfhp_protein", group.get("rfhp_protein")), ("rfht_total", group.get("rfht_total"))):
                    buf[k].append(v)
                n_rows += 1
        if len(buf["chain_uid"]) >= batch_rows:
            flush()
            log(f"  actual rHpy flattening: {n_chains} chains, {n_rows:,} groups ({time.time() - t0:.0f}s)")
    flush()
    writer.close()
    tmp.replace(out_parquet)
    if n_bad:
        log(f"actual rHpy: {n_bad} group rows with a missing position / group / rHpy were dropped")
    log(f"actual rHpy flattened: {n_rows - n_bad:,} group rows, {n_chains} chains -> {out_parquet} "
        f"({time.time() - t0:.0f}s, peak RSS {peak_rss_gb():.2f} GB)")
    return dict(rows=n_rows - n_bad, chains=n_chains, dropped=n_bad)


def validate_against_s4(actual_parquet, s4, log=print):
    a = pd.read_parquet(actual_parquet, columns=["chain_uid", "pdb_id"])
    s4_ids = set(s4.chain_uid.astype(str))
    per = a.groupby("chain_uid").size()
    a_ids = set(per.index.astype(str))
    matched = sorted(s4_ids & a_ids)
    info = dict(s4_chains=len(s4_ids), actual_chains=len(a_ids), matched_chains=len(matched),
                s4_chains_without_actual=len(s4_ids - a_ids),
                actual_chains_not_in_s4=sorted(a_ids - s4_ids)[:200],
                matched_rows=int(per[per.index.isin(matched)].sum()),
                matched_pdb_entries=int(a[a.chain_uid.isin(matched)].pdb_id.nunique()))
    log(f"actual rHpy vs S4: {info['matched_chains']} matching chains ({info['matched_pdb_entries']} PDB entries, "
        f"{info['matched_rows']:,} group rows); {info['s4_chains_without_actual']} S4 chains without actual values; "
        f"{len(a_ids - s4_ids)} actual chains not in the S4 FASTA")
    if not matched:
        raise ValueError("no chain identifier of the actual MENV JSON occurs in the S4 FASTA (check chain ids)")
    return matched, info


# ----------------------------------------------------------------------------------------------------------
# part-wise helpers
# ----------------------------------------------------------------------------------------------------------

def _read_filtered(path, chains, columns=None):
    import pyarrow.parquet as pq
    names = pq.read_schema(path).names
    cols = [c for c in (columns or names) if c in names]
    return pq.read_table(path, columns=cols, filters=[("chain_uid", "in", sorted(chains))]).to_pandas()


def g_parts(K, chains):
    """[(part, relpath, chains of the evaluation set in this part)] for every File G part."""
    chains = set(map(str, chains))
    ridx = KS._rhpy_index(K)
    out = []
    for r in ridx[ridx.file == "G"].sort_values("part").itertuples():
        k = int(r.part)
        cl = K.L(f"{KS.RH}/chain_lists/part_{k:04d}.csv")
        in_part = set(pd.read_csv(cl, dtype=str).chain_uid) if cl.exists() else None
        sel = (in_part & chains) if in_part is not None else chains
        if sel and K.L(r.relpath).exists():
            out.append((k, r.relpath, sorted(sel)))
    return out


def load_groups_for_chains(K, chains, columns=None, log=print):
    """File G rows of `chains` (part by part, row-filtered)."""
    frames = [_read_filtered(K.L(rel), sel, columns or KS.G_COLUMNS) for _, rel, sel in g_parts(K, chains)]
    frames = [f for f in frames if len(f)]
    if not frames:
        raise FileNotFoundError("no File G rows for the evaluation chains: run the rhpy stage first")
    return pd.concat(frames, ignore_index=True)


def concat_compact(parts):
    """pd.concat that keeps categorical columns categorical (union of the categories of all parts)."""
    from pandas.api.types import union_categoricals
    cols = parts[0].columns
    out = {}
    for col in cols:
        vals = [p[col] for p in parts if col in p]
        if all(isinstance(v.dtype, pd.CategoricalDtype) for v in vals):
            out[col] = pd.Series(union_categoricals(vals, ignore_order=True))
        else:
            out[col] = pd.concat(vals, ignore_index=True)
    return pd.DataFrame(out)


DEFAULT_ACTUAL_COLUMNS = {"hpyp": "rfhp_protein", "thpy": "rfht_total"}   # MENV Hpy_p and tHpy of the JSON


def _shrink(df):
    for col in df.columns:
        dt = df[col].dtype
        if dt == object or str(dt) in ("string", "str"):
            df[col] = df[col].astype("category")
        elif dt == np.float64 and col not in ("rhpy", "rhpy_actual", "hpy_s", "hpya", "buried_fraction"):
            df[col] = df[col].astype(np.float32)
    return df


# ----------------------------------------------------------------------------------------------------------
# oracle (true contacts), part by part
# ----------------------------------------------------------------------------------------------------------

def oracle_for_chains(K, chains, rsa_map, log=print, parts=None):
    cfg = K.cfg
    opts = KS._rhpy_options(cfg)
    s4i = K.s4.set_index("chain_uid")
    odir = K.L(ORACLE_DIR)
    odir.mkdir(parents=True, exist_ok=True)
    n_chains = n_groups = 0
    t0 = time.time()
    for k, _, sel in g_parts(K, chains):
        if parts is not None and k not in set(parts):
            continue
        out = odir / f"oracle_part{k:04d}.parquet"
        if out.exists():
            done = pd.read_parquet(out, columns=["chain_uid"])
            n_chains += done.chain_uid.nunique()
            n_groups += len(done)
            continue
        frames, obs = [], {}
        for c in sel:
            p = K.L(f"pdb_ground_truth/S4/{safe_name(c)}.npz")
            if not p.exists() or c not in K.seqs:
                continue
            with np.load(p, allow_pickle=False) as z:
                lab = {key: z[key] for key in z.files}
            if str(lab.get("sequence")) != K.seqs[c]:
                continue
            frames.append(RC.oracle_pairs_from_label(lab, c))
            obs[c] = lab["observed_res"].astype(bool)
        if not frames:
            atomic_to_parquet(pd.DataFrame(columns=["chain_uid", "res_idx0", "group_index"]), out)
            continue
        Dlab = pd.concat(frames, ignore_index=True)
        del frames
        F = RC.nonredundant_group_lists(Dlab, K.lengths, **opts)
        del Dlab
        ch = s4i.loc[list(obs), ["pdb_id", "chain_id", "sequence"]].reset_index()
        G = RC.group_rhpy(F, ch, rsa_map)
        G["residue_observed"] = [bool(obs[c][i]) for c, i in zip(G.chain_uid, G.res_idx0)]
        G = G[["chain_uid", "res_idx0", "group_index", "residue_observed", "n_env_atoms", "hpya", "hpya_gauss",
               "rhpy", "rhpy_gauss"]].rename(columns={"n_env_atoms": "n_env_atoms_oracle", "hpya": "hpya_oracle",
                                                      "hpya_gauss": "hpya_oracle_gauss", "rhpy": "rhpy_oracle",
                                                      "rhpy_gauss": "rhpy_oracle_gauss"})
        atomic_to_parquet(G, out)
        n_chains += len(obs)
        n_groups += len(G)
        log(f"oracle part {k}: {len(obs)} chains with structure labels ({time.time() - t0:.0f}s)")
    log(f"oracle (true contacts): {n_chains} chains, {n_groups:,} groups in {ORACLE_DIR}/")
    return dict(chains=n_chains, groups=n_groups)


# ----------------------------------------------------------------------------------------------------------
# the comparison (same outputs as kaggle_stages.stage_compare)
# ----------------------------------------------------------------------------------------------------------

def stage_compare_lowmem(K, actual_parquet, chains, column_map=None, n_boot=200, log=print):
    t0 = time.time()
    out = K.L(CMP)
    out.mkdir(parents=True, exist_ok=True)
    odir = K.L(ORACLE_DIR)
    parts, infos = [], []
    n_actual = n_aligned = 0
    plist = g_parts(K, chains)
    for i, (k, rel, sel) in enumerate(plist, 1):
        G = _read_filtered(K.L(rel), sel, KS.G_COLUMNS)
        A = _read_filtered(actual_parquet, sel)
        if not len(G) or not len(A):
            continue
        cmap = dict(DEFAULT_ACTUAL_COLUMNS, **(column_map or {}))
        cmap = {k: v for k, v in cmap.items() if v in A.columns}
        A = AR.standardize(A, cmap)
        n_actual += len(A)
        A_al, info = AR.align_all(A, K.seqs, log=lambda *a: None)
        infos.append(info)
        n_aligned += len(A_al)
        op = odir / f"oracle_part{k:04d}.parquet"
        if op.exists():
            O = pd.read_parquet(op)
            if len(O):
                G = G.merge(O, on=["chain_uid", "res_idx0", "group_index"], how="left")
        if not len(A_al):
            continue
        mp = RCMP.merge_predicted_actual(G, A_al)
        del G, A, A_al
        parts.append(_shrink(mp))
        if i % 5 == 0 or i == len(plist):
            log(f"K11: {i}/{len(plist)} parts merged, {sum(len(p) for p in parts):,} groups "
                f"({time.time() - t0:.0f}s, peak RSS {peak_rss_gb():.2f} GB)")
    info = pd.concat(infos, ignore_index=True) if infos else pd.DataFrame()
    atomic_to_csv(info, out / "actual_alignment_per_chain.csv")
    if not parts:
        raise ValueError("no functional group matched between predicted and actual rHpy -- check "
                         "rhpy_comparison/actual_alignment_per_chain.csv")
    m = concat_compact(parts)
    del parts
    m["group_index"] = m.group_index.astype(int)
    log(f"K11: {len(m):,} matched functional groups of {m.chain_uid.nunique()} chains; scoring ...")
    res, m2 = RCMP.compare(m, n_boot=n_boot, seed=K.cfg["SEED"], log=log)
    del m
    for name, df in res.items():
        if isinstance(df, pd.DataFrame):
            atomic_to_csv(df, out / f"{name}.csv")
    summ = dict(res["summary"], actual_rows_read=int(n_actual), actual_rows_aligned=int(n_aligned),
                alignment_status=info.status.value_counts().to_dict() if len(info) else {},
                strip_weight="cubic switching function E[w | strip] (selected S2 method); *_gauss = MENV Gaussian",
                bf="1 - predicted RSA clipped to [0, 1]", hpys="smenv_allh.dat (MENV server)",
                memory_note="low-memory K11: streamed actual JSON, part-wise File G / actual / oracle merge",
                peak_rss_gb=round(peak_rss_gb(), 2), seconds=round(time.time() - t0, 1),
                created=time.strftime("%Y-%m-%d %H:%M:%S"))
    summ.update(KS._group_count_check(K, None))
    atomic_write_json(out / "SCORE_SUMMARY.json", summ)
    atomic_to_parquet(_shrink(m2), out / "merged_predicted_vs_actual.parquet")
    RCMP.figures(m2, K.L("figures/rhpy_comparison"), log)
    log(f"K11 comparison done in {time.time() - t0:.0f}s; peak RSS {peak_rss_gb():.2f} GB")
    return res, m2
