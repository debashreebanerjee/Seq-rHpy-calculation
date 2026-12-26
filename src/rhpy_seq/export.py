"""Export of the S4 sequence-derived neighbour lists (Files A-F), sharded + indexed.

PDB residue numbers / insertion codes are ANNOTATIONS joined from the S4 evaluation
mapping when available; they never influence any prediction.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .chemistry import build_chain_atom_table
from .config import P
from .io_utils import atomic_to_csv, atomic_to_parquet, atomic_write_json, load_npz_checked, safe_name, sha256_file

REGION_LABEL = np.array(["none", "inner_0_to_4p55", "transition_4p55_to_4p75"])
SCOPE_LABEL = np.array(["inter_residue", "intra_residue"])

FILE_NAMES = dict(A="S4_neighbours_0_to_4p55", B="S4_neighbours_4p55_to_4p75", C="S4_weighted_neighbours",
                  D="S4_atomwise_neighbourlist", E="S4_residue_contact_predictions", F="S4_prediction_coverage")

SCHEMA_PAIRS = [
    ("chain_uid", "PDB-ID_chain identifier from the S4 FASTA header"),
    ("pdb_id", "PDB entry"), ("chain_id", "author chain identifier"),
    ("pair_id", "stable identifier chain|res_i:atom_i|res_j:atom_j (1-based residue positions)"),
    ("pair_scope", "inter_residue (predicted by the hierarchical model) or intra_residue (S2 residue-type prior)"),
    ("interaction_scope", "always 'intrachain': interchain contacts are NOT predicted"),
    ("res_i_idx0 / res_i_seqpos1", "zero-based index / one-based position in the FASTA sequence"),
    ("res_i_aa", "one-letter residue"), ("res_i_pdb_resnum / res_i_pdb_icode", "PDB numbering (annotation, may be blank)"),
    ("atom_i / element_i / atom_i_uid", "canonical heavy atom generated from sequence; uid = chain|pos1|atom"),
    ("seq_separation", "j - i in sequence positions (0 for intra-residue)"),
    ("residue_p_le_4p55 / residue_p_le_4p75", "calibrated residue-pair cumulative probabilities"),
    ("p_inner_0_4p55", "P(d <= 4.55 A | sequence)"), ("p_transition_4p55_4p75", "P(4.55 < d <= 4.75 A | sequence)"),
    ("p_outside", "P(d > 4.75 A | sequence) = 1 - p_le_4p75"), ("p_le_4p75", "p_inner + p_transition"),
    ("expected_switch_weight", "PREDICTED E[w(D)] (not a distance); see README_SMOOTHING_METHOD.md"),
    ("strip_conditional_weight", "PREDICTED E[w(D) | 4.55 < D <= 4.75 A, sequence]: the weight a strip neighbour gets "
                                 "in the post-prediction rHpy1 smoothing, mode 'conditional' (Files G/H)"),
    ("predicted_region", "hard assignment with S2-validation thresholds: inner / transition / none"),
    ("prediction_source", "sequence_only_model (never structure-measured)"),
    ("model_bundle_sha256", "hash of the frozen model bundle that produced the row"),
]


def _annotation(cfg, uid, L):
    lab = load_npz_checked(P(cfg, "pdb_ground_truth", "S4", f"{safe_name(uid)}.npz"))
    if lab is None or int(lab["L"]) != L:
        return np.full(L, "", dtype=object), np.full(L, "", dtype=object)
    rn = np.where(lab["observed_res"], lab["pdb_resnum"].astype(str), "")
    return rn.astype(object), lab["pdb_icode"].astype(object)


def expand_chain(cfg, row, sha):
    """Return (pairs_df, atoms_df, residue_df) for one predicted chain."""
    seq = str(load_npz_checked(row.residue_file)["sequence"]) if isinstance(row.residue_file, str) else ""
    L = len(seq)
    tab = build_chain_atom_table(seq)
    atoms = pd.read_parquet(row.atom_pair_file)
    rn, ic = _annotation(cfg, row.chain_uid, L)
    ri = tab["res_idx"]
    names = tab["atom_name"]
    gmap = cfg["_GROUP_MAP"]
    if len(atoms):
        intra = atoms.scope.to_numpy() == 1
        aa_ = tab["aa"]
        same = np.zeros(len(atoms), dtype=bool)
        ii, jj = atoms.atom_i.to_numpy()[intra], atoms.atom_j.to_numpy()[intra]
        same[intra] = [gmap.get((aa_[x], names[x])) == gmap.get((aa_[y], names[y])) for x, y in zip(ii, jj)]
        atoms = atoms[~same].reset_index(drop=True)   # MENV: atoms of the target group itself are excluded
    elem = tab["element"]
    aa = tab["aa"]
    uid = row.chain_uid
    pos1 = (ri + 1).astype(str)
    atom_uid = np.char.add(np.char.add(f"{uid}|", pos1), np.char.add("|", names.astype(str))).astype(object)
    a, b = atoms.atom_i.to_numpy(), atoms.atom_j.to_numpy()
    p_le = (atoms.p_in + atoms.p_tr).to_numpy()
    tag = np.char.add(np.char.add(pos1, ":"), names.astype(str))          # "pos1:ATOM"
    pair_id = np.char.add(np.char.add(f"{uid}|", tag[a]), np.char.add("|", tag[b])) if len(a) else np.empty(0, dtype=str)
    pairs = pd.DataFrame({
        "chain_uid": uid, "pdb_id": row.pdb_id, "chain_id": row.chain_id, "pair_id": pair_id.astype(object),
        "pair_scope": SCOPE_LABEL[atoms.scope.to_numpy().astype(int)], "interaction_scope": "intrachain",
        "res_i_idx0": ri[a], "res_i_seqpos1": ri[a] + 1, "res_i_aa": aa[a], "res_i_pdb_resnum": rn[ri[a]],
        "res_i_pdb_icode": ic[ri[a]], "atom_i": names[a], "element_i": elem[a], "atom_i_uid": atom_uid[a],
        "res_j_idx0": ri[b], "res_j_seqpos1": ri[b] + 1, "res_j_aa": aa[b], "res_j_pdb_resnum": rn[ri[b]],
        "res_j_pdb_icode": ic[ri[b]], "atom_j": names[b], "element_j": elem[b], "atom_j_uid": atom_uid[b],
        "seq_separation": ri[b] - ri[a], "residue_p_le_4p55": atoms.res_c25.to_numpy(),
        "residue_p_le_4p75": atoms.res_c45.to_numpy(), "p_inner_0_4p55": atoms.p_in.to_numpy(),
        "p_transition_4p55_4p75": atoms.p_tr.to_numpy(), "p_outside": np.clip(1 - p_le, 0, 1), "p_le_4p75": p_le,
        "expected_switch_weight": atoms.ew.to_numpy(),
        "strip_conditional_weight": atoms.ws.to_numpy() if "ws" in atoms.columns else np.full(len(atoms), np.nan),
        "predicted_region": REGION_LABEL[atoms.region.to_numpy().astype(int)],
        "prediction_source": "sequence_only_model", "model_bundle_sha256": sha})
    # atomwise adjacency (both directions; every atom, also with zero neighbours)
    adj = pd.DataFrame({"atom_index": np.arange(len(ri))})
    if len(a):
        reg = np.r_[atoms.region.to_numpy(), atoms.region.to_numpy()].astype(int)
        pp = np.r_[p_le, p_le]
        ee = np.r_[atoms.ew.to_numpy(), atoms.ew.to_numpy()]
        both = pd.DataFrame({"atom": np.r_[a, b], "nb": np.r_[b, a], "nb_uid": atom_uid[np.r_[b, a]],
                             "reg_lbl": REGION_LABEL[reg], "is_in": reg == 1, "is_tr": reg == 2,
                             "p_in": np.r_[atoms.p_in.to_numpy(), atoms.p_in.to_numpy()], "ew": ee,
                             "p_s": np.char.mod("%.4g", pp), "ew_s": np.char.mod("%.4g", ee)})
        both = both.sort_values(["atom", "nb"], kind="stable")
        agg = both.groupby("atom", sort=True).agg(
            n_neighbours_inner=("is_in", "sum"), n_neighbours_transition=("is_tr", "sum"),
            n_neighbours_retained=("nb", "size"), sum_expected_switch_weight=("ew", "sum"), sum_p_inner=("p_in", "sum"),
            neighbour_atom_uids=("nb_uid", ";".join), neighbour_regions=("reg_lbl", ";".join),
            neighbour_p_le_4p75=("p_s", ";".join), neighbour_expected_weights=("ew_s", ";".join))
        adj = adj.merge(agg, left_on="atom_index", right_index=True, how="left")
    for c, v in (("n_neighbours_inner", 0), ("n_neighbours_transition", 0), ("n_neighbours_retained", 0),
                 ("sum_expected_switch_weight", 0.0), ("sum_p_inner", 0.0), ("neighbour_atom_uids", ""),
                 ("neighbour_regions", ""), ("neighbour_p_le_4p75", ""), ("neighbour_expected_weights", "")):
        if c not in adj:
            adj[c] = v
        adj[c] = adj[c].fillna(v)
    for c in ("n_neighbours_inner", "n_neighbours_transition", "n_neighbours_retained"):
        adj[c] = adj[c].astype(int)
    adj.insert(0, "chain_uid", uid)
    adj.insert(1, "atom_uid", atom_uid)
    adj.insert(2, "res_idx0", ri)
    adj.insert(3, "res_seqpos1", ri + 1)
    adj.insert(4, "res_aa", aa)
    adj.insert(5, "res_pdb_resnum", rn[ri] if L else [])
    adj.insert(6, "atom_name", names)
    adj.insert(7, "element", elem)
    adj["prediction_source"] = "sequence_only_model"
    # residue-level rows
    res = load_npz_checked(row.residue_file)
    th = cfg["_THRESHOLDS"]
    if L >= 2:
        pi, pj = np.triu_indices(L, k=1)
        c25, c45 = res["c25"].astype(np.float32), res["c45"].astype(np.float32)
        keep = (np.nan_to_num(c45) >= cfg["RES_EXPORT_MIN_PROB"]) | ((pj - pi) == 1)
        sl = np.flatnonzero(keep)
        seqarr = np.array(list(seq))
        residue = pd.DataFrame({
            "chain_uid": uid, "pdb_id": row.pdb_id, "chain_id": row.chain_id, "res_i_idx0": pi[sl],
            "res_i_seqpos1": pi[sl] + 1, "res_i_aa": seqarr[pi[sl]], "res_i_pdb_resnum": rn[pi[sl]],
            "res_j_idx0": pj[sl], "res_j_seqpos1": pj[sl] + 1, "res_j_aa": seqarr[pj[sl]], "res_j_pdb_resnum": rn[pj[sl]],
            "seq_separation": pj[sl] - pi[sl], "p_le_4p55": c25[sl], "p_le_4p75": c45[sl],
            "p_inner_0_4p55": c25[sl], "p_transition_4p55_4p75": np.clip(c45[sl] - c25[sl], 0, 1),
            "p_outside": np.clip(1 - c45[sl], 0, 1),
            "baselineA_p_le_4p55_raw": res["baselineA_raw25"].astype(np.float32)[sl],
            "predicted_contact_le_4p55": (c25[sl] >= th["residue_le_4p55"]).astype(np.int8),
            "predicted_contact_le_4p75": (c45[sl] >= th["residue_le_4p75"]).astype(np.int8),
            "covered_by_esm": np.isfinite(c45[sl]), "prediction_source": "sequence_only_model",
            "model_bundle_sha256": sha})
    else:
        residue = pd.DataFrame()
    return pairs, adj, residue


def export_all(cfg, log, s4, bundle):
    from .rhpy_interface import group_lookup
    cfg["_THRESHOLDS"] = bundle["thresholds"]
    gcsv = cfg.get("FUNCTIONAL_GROUPS_CSV")
    if gcsv:
        groups = pd.read_csv(gcsv)
    else:   # MENV functional groups (menv_tables.py); the provisional backbone/side-chain split is no longer used
        from .menv_tables import GROUPS
        groups = pd.DataFrame([dict(residue=a, group_id=f"{g}_{code}", atoms=";".join(atoms))
                               for a, gl in GROUPS.items() for g, code, atoms in gl])
    cfg["_GROUP_MAP"] = group_lookup(groups)
    cfg["_GROUP_SOURCE"] = str(gcsv) if gcsv else "MENV functional groups (menv_tables.py, MENV server data file)"
    out = P(cfg, "s4_neighbourlists")
    man = pd.read_csv(P(cfg, "s4_test_results", "prediction_manifest.csv"))
    ok = man[man.status.astype(str).str.startswith("ok")].reset_index(drop=True)
    sha = bundle["sha256"]
    shard = cfg["SHARD_CHAINS"]
    index = []
    for s in range(0, len(ok), shard):
        part = ok.iloc[s:s + shard]
        k = s // shard
        paths = {f: out / f"{FILE_NAMES[f]}_parts" / f"{FILE_NAMES[f]}_part{k:04d}.csv.gz" for f in "ABCDE"}
        if not cfg.get("EXPORT_CSV_PARTS", True):
            paths = {f: p.with_name(p.name.replace(".csv.gz", ".parquet")) for f, p in paths.items()}
        if all(p.exists() for p in paths.values()) and not cfg["OVERWRITE"]:
            for f, p in paths.items():
                index.append(dict(file=f, part=k, path=str(p), chains=len(part), first_chain=part.chain_uid.iloc[0],
                                  last_chain=part.chain_uid.iloc[-1], rows=np.nan, sha256=sha256_file(p)))
            continue
        acc = {f: [] for f in "ABCDE"}
        for r in part.itertuples():
            pairs, adj, residue = expand_chain(cfg, r, sha)
            acc["A"].append(pairs[pairs.predicted_region == "inner_0_to_4p55"])
            acc["B"].append(pairs[pairs.predicted_region == "transition_4p55_to_4p75"])
            acc["C"].append(pairs)
            acc["D"].append(adj)
            acc["E"].append(residue)
        for f in "ABCDE":
            df = pd.concat(acc[f], ignore_index=True) if acc[f] else pd.DataFrame()
            if cfg.get("EXPORT_CSV_PARTS", True):
                atomic_to_csv(df, paths[f], gzip_output=True)
            atomic_to_parquet(df, paths[f].with_name(paths[f].name.replace(".csv.gz", ".parquet")))
            index.append(dict(file=f, part=k, path=str(paths[f]), chains=len(part), first_chain=part.chain_uid.iloc[0],
                              last_chain=part.chain_uid.iloc[-1], rows=len(df), sha256=sha256_file(paths[f])))
        log(f"export shard {k}: {len(part)} chains")
    idx = pd.DataFrame(index)
    atomic_to_csv(idx, out / "INDEX_partitioned_outputs.csv")
    # combined single CSVs only if small enough
    combined = {}
    for f in "ABCDE":
        parts = sorted((out / f"{FILE_NAMES[f]}_parts").glob("*.parquet"))
        pq_bytes = sum(p.stat().st_size for p in parts)
        est_gb = pq_bytes * 8 / 1024 ** 3
        target = out / f"{FILE_NAMES[f]}.csv"
        if parts and est_gb <= cfg["COMBINED_CSV_MAX_GB"]:
            import pyarrow.csv as pacsv
            import pyarrow.parquet as pq
            tmp = target.with_name(target.name + ".tmp")
            writer, schema = None, None
            for p in parts:
                t = pq.read_table(str(p))
                if t.num_rows == 0:
                    continue
                if writer is None:
                    schema = t.schema
                    writer = pacsv.CSVWriter(str(tmp), schema)
                writer.write_table(t if t.schema.equals(schema) else t.select(schema.names).cast(schema))
            if writer is not None:
                writer.close()
                os.replace(tmp, target)
            combined[f] = dict(path=str(target), estimated_gb=est_gb, written=True)
        else:
            combined[f] = dict(path=None, estimated_gb=est_gb, written=False,
                               reason="exceeds COMBINED_CSV_MAX_GB; use the partitioned csv.gz / parquet parts + INDEX")
    cov = coverage_manifest(cfg, s4, man)
    atomic_to_csv(cov, out / f"{FILE_NAMES['F']}.csv")
    write_schema(out, sha, combined, cfg["_GROUP_SOURCE"])
    atomic_write_json(out / "export_summary.json", dict(combined_csvs=combined, n_chains_exported=len(ok),
                                                        n_s4_records=len(s4), model_bundle_sha256=sha))
    return idx, cov, combined


def coverage_manifest(cfg, s4, man):
    m = man.drop(columns=[c for c in ("header", "pdb_id", "chain_id", "length", "canonical") if c in man.columns])
    cov = s4[["record_index", "header", "chain_uid", "pdb_id", "chain_id", "length", "canonical",
              "noncanonical_letters"]].merge(m, on=["record_index", "chain_uid"], how="left")
    cov["status"] = cov.status.fillna("not_attempted")
    cov["residue_count"] = cov.length
    cov["exclusions"] = np.where(cov.length < 2, "fewer than 2 residues: no residue pairs (atoms and intra-residue pairs only)", "")
    cov["exclusions"] = np.where(cov.status.astype(str).str.contains("windowed_partial"),
                                 "some residue pairs not covered by any ESM window (no prediction for them)", cov.exclusions)
    cov["interchain_predictions"] = "none (intrachain model only)"
    try:
        audit = pd.read_csv(P(cfg, "s4_test_results", "s4_structure_mapping_audit.csv"))
        cov = cov.merge(audit[["chain_uid", "status"]].rename(columns={"status": "structure_evaluation_status"}),
                        on="chain_uid", how="left")
    except FileNotFoundError:
        cov["structure_evaluation_status"] = "not_run"
    cov["structure_evaluation_status"] = cov.structure_evaluation_status.fillna("not_in_evaluation_subset")
    assert len(cov) == len(s4) and cov.record_index.is_unique
    return cov


def write_schema(out, sha, combined, group_source=""):
    lines = ["# S4 sequence-derived neighbour lists -- schema", "",
             f"Model bundle sha256: `{sha}`", "",
             "All predictions are SEQUENCE-DERIVED (no S4 coordinates were read at inference).",
             "Pairs are listed once (i < j; atom_i in the lower-index residue). File D lists every atom",
             "with BOTH directions of each retained pair (symmetric adjacency), including atoms with zero neighbours.",
             f"Intra-residue pairs inside the same functional group are removed; group table: {group_source}.", "",
             "| file | name | content |", "|---|---|---|"]
    desc = dict(A="pairs with predicted_region = inner_0_to_4p55", B="pairs with predicted_region = transition_4p55_to_4p75",
                C="all retained pairs (P(d<=4.75) >= STORE_MIN_PROB) with probabilities and expected weights",
                D="one row per canonical heavy atom with its neighbour list", E="residue pairs with P(d<=4.75) >= RES_EXPORT_MIN_PROB (plus all i,i+1)",
                F="one row per S4 FASTA record: status, counts, paths, warnings")
    for f in "ABCDEF":
        lines.append(f"| {f} | {FILE_NAMES[f]} | {desc[f]} |")
    lines += ["", "## Pair columns (Files A-C)", ""] + [f"* `{c}` -- {d}" for c, d in SCHEMA_PAIRS]
    lines += ["", "## Combined single-file CSVs", ""] + [f"* {f}: {v}" for f, v in combined.items()]
    (Path(out) / "SCHEMA.md").write_text("\n".join(lines) + "\n")


def zip_outputs(cfg, log, include_parts=True):
    out = P(cfg, "final_package")
    zips = []
    groups = {"S4_neighbourlists_and_reports.zip": [P(cfg, "s4_neighbourlists", n) for n in
                                                    ("INDEX_partitioned_outputs.csv", "SCHEMA.md", "export_summary.json",
                                                     "S4_prediction_coverage.csv", "INDEX_rhpy1_smoothed.csv",
                                                     "SCHEMA_rhpy1_smoothed.md", "rhpy1_smoothed_summary.json",
                                                     "rhpy1_smoothed_checks.csv")] +
              sorted(P(cfg, "s4_neighbourlists").glob("S4_*.csv")) +
              sorted(P(cfg, "validation_results").glob("*.csv")) + sorted(P(cfg, "s4_test_results").glob("*.csv")) +
              sorted(P(cfg, "s4_test_results").glob("*.json")) + sorted(P(cfg, "figures").glob("*.png")) +
              sorted(P(cfg, "reports").glob("*")) + sorted(P(cfg, "datasets").glob("*.json"))}
    if include_parts:
        from .postsmooth import FILE_G, FILE_H
        for f, nm in list(FILE_NAMES.items()) + [("G", FILE_G), ("H", FILE_H)]:
            d = P(cfg, "s4_neighbourlists", f"{nm}_parts")
            if d.exists():
                groups[f"{nm}_parts.zip"] = sorted(d.glob("*.csv.gz")) or sorted(d.glob("*.parquet"))
    for zname, files in groups.items():
        files = list(dict.fromkeys(Path(f) for f in files))      # a file matched twice is zipped once
        zp = out / zname
        tmp = zp.with_name(zp.name + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for f in files:
                f = Path(f)
                if f.exists() and f.is_file():
                    z.write(f, arcname=str(f.relative_to(cfg["PROJECT_ROOT"])),
                            compress_type=zipfile.ZIP_STORED if f.suffix == ".gz" else zipfile.ZIP_DEFLATED)
        os.replace(tmp, zp)
        zips.append(zp)
        log(f"zip written: {zp} ({zp.stat().st_size / 1024 ** 2:.1f} MB)")
    return zips
