"""Post-prediction smoothing for rHpy1 -- applied AFTER training, selection and S4 prediction.

rHpy1 (structural) counts an environment atom with weight 1 when it lies inside the
cut-off.  The smoothing of Bandyopadhyay & Mehler (2008, Eq. 2), with the fixed strip used
in this project, turns that into

    s_ij = 1        if d_ij <= 4.55 A                (inner shell: used AS-IS, exactly like rHpy1)
    s_ij = w(d_ij)  if 4.55 A < d_ij <= 4.75 A       (annular strip: switching function)
    s_ij = 0        otherwise
    w(d) = 1 - 3t^2 + 2t^3,   t = (d - 4.55) / 0.20

The sequence-only model predicts the REGION of every neighbour (File A = inner, File B =
strip) but no distance, so the strip weight needs a distance-free value.  Modes:

  midpoint     w(4.65 A) = 0.5 for every strip neighbour            (no fitted parameter)
  wbar         E[w(D) | 4.55 < D <= 4.75], mean over S2-FIT strip pairs (one number from S2)
  conditional  w_hat(x) = E[w(D) | pair in strip, sequence features x]  (Method-B regressor,
               fitted on S2-FIT strip pairs; intra-residue pairs use the S2 residue-type prior)
  exact        w(d) -- ONLY when a measured distance exists (structure-derived lists)

Reference schemes, reported on S2 validation but never selected:
  hard_4p55    strip weight 0  (= unsmoothed rHpy1 with a 4.55 A cut-off)
  hard_4p75    strip weight 1  (= unsmoothed rHpy1 with a 4.75 A cut-off)

The deployed mode is chosen on S2 VALIDATION chains only (selection.freeze_posthoc_smoothing)
and frozen in models/final/posthoc_smoothing.json.  This module never reads structures and
never reads S4 labels; it only transforms already-exported predictions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import P
from .io_utils import atomic_to_csv, atomic_to_parquet, atomic_write_json, read_json, sha256_file
from .switching import R_INNER, R_OUTER, switching_weight

MODES = ("midpoint", "wbar", "conditional")          # deployable, simplest first
REFERENCE_MODES = ("hard_4p55", "hard_4p75")
ALL_MODES = MODES + REFERENCE_MODES + ("exact",)
INNER, STRIP = 1, 2
REGION_TEXT = {"inner_0_to_4p55": INNER, "transition_4p55_to_4p75": STRIP, "none": 0, "outside": 0,
               "inner": INNER, "strip": STRIP, "transition": STRIP}
FILE_G = "S4_rhpy1_smoothed_neighbours"
FILE_H = "S4_rhpy1_smoothed_atom_counts"


def midpoint_weight(switch_kind="charmm_cubic"):
    return float(switching_weight(0.5 * (R_INNER + R_OUTER), kind=switch_kind))


def region_codes(region):
    """Accept 0/1/2 integers or the region labels used in the exported files."""
    r = pd.Series(region)
    if r.dtype.kind in "iub":
        return r.to_numpy().astype(np.int8)
    if r.dtype.kind == "f":
        return np.nan_to_num(r.to_numpy(), nan=0).astype(np.int8)
    codes = r.astype(str).map(REGION_TEXT)
    if codes.isna().any():
        raise ValueError(f"unknown region labels: {sorted(set(r[codes.isna()].astype(str)))[:5]}")
    return codes.to_numpy().astype(np.int8)


def strip_weight(mode, n, wbar=None, conditional=None, distance=None, switch_kind="charmm_cubic"):
    """Weight given to n neighbours that lie (or are predicted to lie) in the 4.55-4.75 A strip."""
    if mode == "midpoint":
        return np.full(n, midpoint_weight(switch_kind))
    if mode == "wbar":
        if wbar is None or not np.isfinite(wbar):
            raise ValueError("mode 'wbar' needs the S2 strip-mean weight wbar")
        return np.full(n, float(wbar))
    if mode == "conditional":
        if conditional is None:
            raise ValueError("mode 'conditional' needs the per-pair strip-conditional weight column")
        c = np.asarray(conditional, dtype=np.float64)
        if np.isnan(c).any():
            if wbar is None:
                raise ValueError("conditional weights contain NaN and no wbar fallback was given")
            c = np.where(np.isnan(c), wbar, c)
        return np.clip(c, 0.0, 1.0)
    if mode == "exact":
        if distance is None:
            raise ValueError("mode 'exact' needs measured distances (structure-derived lists only)")
        d = np.asarray(distance, dtype=np.float64)
        if np.any((d <= R_INNER) | (d > R_OUTER)):
            raise ValueError("mode 'exact': a strip neighbour has a distance outside (4.55, 4.75]")
        return switching_weight(d, kind=switch_kind)
    if mode == "hard_4p55":
        return np.zeros(n)
    if mode == "hard_4p75":
        return np.ones(n)
    raise ValueError(f"unknown post-hoc smoothing mode {mode!r}; choose from {ALL_MODES}")


def rhpy1_weights(region, mode, wbar=None, conditional=None, distance=None, switch_kind="charmm_cubic"):
    """s = 1 for inner neighbours (as-is), strip_weight(...) for strip neighbours, 0 otherwise."""
    reg = region_codes(region)
    s = np.zeros(len(reg))
    s[reg == INNER] = 1.0
    m = reg == STRIP
    if m.any():
        s[m] = strip_weight(mode, int(m.sum()), wbar,
                            None if conditional is None else np.asarray(conditional)[m],
                            None if distance is None else np.asarray(distance)[m], switch_kind)
    return s


def smooth_neighbour_table(inner, strip, mode, wbar=None, conditional_col="strip_conditional_weight",
                           distance_col=None, switch_kind="charmm_cubic"):
    """THE post-prediction step.  inner = File A rows (predicted d <= 4.55 A), strip = File B rows
    (predicted 4.55 < d <= 4.75 A).  Returns one table: inner rows with rhpy1_weight = 1 and strip
    rows with rhpy1_weight = smoothed strip weight.  Works on any table with these two parts
    (e.g. your own rHpy1 neighbour lists, or structure-measured lists with distance_col='distance_A')."""
    inner = inner.copy()
    strip = strip.copy()
    inner["rhpy1_region"] = "inner_0_to_4p55"
    strip["rhpy1_region"] = "strip_4p55_to_4p75"
    inner["rhpy1_weight"] = 1.0
    cond = None
    if mode == "conditional":
        if conditional_col not in strip.columns:
            raise KeyError(f"strip table has no '{conditional_col}' column (files exported before this column "
                           "existed): re-run S4 prediction + export, or use mode='wbar'")
        cond = strip[conditional_col].to_numpy(dtype=np.float64)
    dist = strip[distance_col].to_numpy(dtype=np.float64) if (mode == "exact" and distance_col) else None
    strip["rhpy1_weight"] = strip_weight(mode, len(strip), wbar, cond, dist, switch_kind)
    out = pd.concat([inner, strip], ignore_index=True)
    out["rhpy1_strip_mode"] = mode
    return out


def atom_counts(smoothed, atom_i="atom_i_uid", atom_j="atom_j_uid", atoms=None):
    """Per-atom rHpy1 neighbour counts (both directions of every pair).
    atoms: optional table with an 'atom_uid' column listing EVERY atom (zero-neighbour atoms kept)."""
    a = smoothed[atom_i].to_numpy()
    b = smoothed[atom_j].to_numpy()
    w = smoothed.rhpy1_weight.to_numpy(dtype=np.float64)
    isin = (smoothed.rhpy1_region == "inner_0_to_4p55").to_numpy()
    both = pd.DataFrame({"atom_uid": np.r_[a, b], "w": np.r_[w, w], "inner": np.r_[isin, isin]})
    both["strip"] = ~both.inner
    both["w_strip"] = np.where(both.strip, both.w, 0.0)
    g = both.groupby("atom_uid", sort=False).agg(n_inner_neighbours=("inner", "sum"),
                                                 n_strip_neighbours=("strip", "sum"),
                                                 sum_strip_weights=("w_strip", "sum"),
                                                 rhpy1_smoothed_count=("w", "sum")).reset_index()
    if atoms is not None:
        g = atoms.merge(g, on="atom_uid", how="left")
        for c in ("n_inner_neighbours", "n_strip_neighbours", "sum_strip_weights", "rhpy1_smoothed_count"):
            g[c] = g[c].fillna(0)
    g["n_inner_neighbours"] = g.n_inner_neighbours.astype(int)
    g["n_strip_neighbours"] = g.n_strip_neighbours.astype(int)
    g["count_hard_4p55"] = g.n_inner_neighbours
    g["count_hard_4p75"] = g.n_inner_neighbours + g.n_strip_neighbours
    return g


def check_smoothed(smoothed, n_inner_rows=None, n_strip_rows=None):
    """Assertions used by the notebook and the sanity suite. Returns {check: bool}."""
    reg = smoothed.rhpy1_region
    w = smoothed.rhpy1_weight.to_numpy(dtype=np.float64)
    res = {"only_two_regions": bool(reg.isin(["inner_0_to_4p55", "strip_4p55_to_4p75"]).all()),
           "inner_weight_is_exactly_1": bool(np.all(w[(reg == "inner_0_to_4p55").to_numpy()] == 1.0)),
           "strip_weights_in_0_1": bool(np.all((w[(reg == "strip_4p55_to_4p75").to_numpy()] >= 0) &
                                               (w[(reg == "strip_4p55_to_4p75").to_numpy()] <= 1))),
           "weights_finite": bool(np.isfinite(w).all())}
    if "pair_id" in smoothed.columns:
        res["no_duplicate_pairs"] = bool(not smoothed.pair_id.duplicated().any())
    if n_inner_rows is not None:
        res["inner_rows_match_file_A"] = int((reg == "inner_0_to_4p55").sum()) == int(n_inner_rows)
    if n_strip_rows is not None:
        res["strip_rows_match_file_B"] = int((reg == "strip_4p55_to_4p75").sum()) == int(n_strip_rows)
    return res


def group_unit_hpy(smoothed, groups_df):
    """Eq. 1 with unit fragment constants on the smoothed list: for every functional-group
    instance A, sum over environment atoms b (not in A) of max_{a in A} s_ab.  With hard
    (deterministic) weights the max is exact, as in structural rHpy1.  PROVISIONAL groups unless the
    paper's table is supplied."""
    from .rhpy_interface import group_lookup
    gmap = group_lookup(groups_df)
    cols = dict(t_res="res_i_idx0", t_aa="res_i_aa", t_atom="atom_i", e_res="res_j_idx0", e_aa="res_j_aa",
                e_atom="atom_j")
    a = pd.DataFrame({k: smoothed[v].to_numpy() for k, v in cols.items()})
    a["chain_uid"] = smoothed.chain_uid.to_numpy()
    a["s"] = smoothed.rhpy1_weight.to_numpy()
    b = a.rename(columns={"t_res": "e_res", "t_aa": "e_aa", "t_atom": "e_atom",
                          "e_res": "t_res", "e_aa": "t_aa", "e_atom": "t_atom"})
    both = pd.concat([a, b], ignore_index=True)
    both["t_group"] = [gmap.get((x, y)) for x, y in zip(both.t_aa, both.t_atom)]
    both["e_group"] = [gmap.get((x, y)) for x, y in zip(both.e_aa, both.e_atom)]
    both = both[both.t_group.notna()]
    both = both[~((both.t_res == both.e_res) & (both.t_group == both.e_group))]
    if both.empty:
        return pd.DataFrame(columns=["chain_uid", "res_idx0", "group_id", "unit_hpy_smoothed", "n_env_atoms"])
    both["env"] = both.e_res.astype(str) + ":" + both.e_atom.astype(str)
    env = both.groupby(["chain_uid", "t_res", "t_group", "env"], sort=False).s.max().reset_index()
    out = env.groupby(["chain_uid", "t_res", "t_group"]).agg(unit_hpy_smoothed=("s", "sum"),
                                                              n_env_atoms=("s", "size")).reset_index()
    return out.rename(columns={"t_res": "res_idx0", "t_group": "group_id"})


# ----------------------------------------------------------------------------
# Frozen configuration + application to the exported S4 Files A and B
# ----------------------------------------------------------------------------

def frozen_path(cfg):
    return P(cfg, "models", "final", "posthoc_smoothing.json")


def load_frozen(cfg):
    fz = read_json(frozen_path(cfg))
    if not fz:
        raise FileNotFoundError("models/final/posthoc_smoothing.json not found: run "
                                "selection.freeze_posthoc_smoothing(cfg, log) first (S2 validation only)")
    if fz.get("s4_used_for_any_decision") is not False:
        raise RuntimeError("post-hoc smoothing file does not certify that S4 was unused")
    return fz


def _parts(cfg, file_key):
    from .export import FILE_NAMES
    d = P(cfg, "s4_neighbourlists", f"{FILE_NAMES[file_key]}_parts")
    return {int(p.stem.split("_part")[-1]): p for p in sorted(d.glob("*.parquet"))}


def apply_to_s4(cfg, log, mode=None, bundle_sha=None):
    """Read the exported S4 Files A (inner) and B (strip) shard by shard and write
    File G (smoothed neighbour list) and File H (per-atom rHpy1 counts, every atom)."""
    fz = load_frozen(cfg)
    chosen = fz["mode"]
    mode = mode or chosen
    if mode not in ALL_MODES or mode == "exact":
        raise ValueError(f"mode {mode!r} cannot be applied to sequence-derived predictions")
    if bundle_sha and fz.get("bundle_sha256") and fz["bundle_sha256"] != bundle_sha:
        raise RuntimeError("posthoc_smoothing.json was frozen for a different model bundle; re-run the freeze cell")
    A, Bp, Dp = _parts(cfg, "A"), _parts(cfg, "B"), _parts(cfg, "D")
    if not A or set(A) != set(Bp):
        raise FileNotFoundError("Files A/B parquet parts not found or inconsistent: run the export cell first")
    out = P(cfg, "s4_neighbourlists")
    gdir, hdir = out / f"{FILE_G}_parts", out / f"{FILE_H}_parts"
    gdir.mkdir(parents=True, exist_ok=True)
    hdir.mkdir(parents=True, exist_ok=True)
    index, checks = [], []
    tot = dict(inner_pairs=0, strip_pairs=0, strip_weight_sum=0.0, atoms=0, smoothed_count_sum=0.0)
    for k in sorted(A):
        fa, fb = pd.read_parquet(A[k]), pd.read_parquet(Bp[k])
        sm = smooth_neighbour_table(fa, fb, mode, fz["wbar"], switch_kind=fz["switch_kind"])
        ck = check_smoothed(sm, len(fa), len(fb))
        checks.append(dict(part=k, **ck))
        if not all(ck.values()):
            raise AssertionError(f"post-hoc smoothing checks failed on part {k}: {ck}")
        keep = [c for c in ("chain_uid", "pdb_id", "chain_id", "pair_id", "pair_scope", "interaction_scope",
                            "res_i_idx0", "res_i_seqpos1", "res_i_aa", "res_i_pdb_resnum", "atom_i", "element_i",
                            "atom_i_uid", "res_j_idx0", "res_j_seqpos1", "res_j_aa", "res_j_pdb_resnum", "atom_j",
                            "element_j", "atom_j_uid", "seq_separation", "p_inner_0_4p55", "p_transition_4p55_4p75",
                            "strip_conditional_weight", "rhpy1_region", "rhpy1_weight", "rhpy1_strip_mode",
                            "prediction_source", "model_bundle_sha256") if c in sm.columns]
        sm = sm[keep]
        atoms = None
        if k in Dp:
            atoms = pd.read_parquet(Dp[k], columns=["chain_uid", "atom_uid", "res_idx0", "res_seqpos1", "res_aa",
                                                    "res_pdb_resnum", "atom_name", "element"])
        cnt = atom_counts(sm, atoms=atoms)
        cnt["rhpy1_strip_mode"] = mode
        gp, hp = gdir / f"{FILE_G}_part{k:04d}.csv.gz", hdir / f"{FILE_H}_part{k:04d}.csv.gz"
        for df, p in ((sm, gp), (cnt, hp)):
            atomic_to_csv(df, p, gzip_output=True)
            atomic_to_parquet(df, p.with_name(p.name.replace(".csv.gz", ".parquet")))
        index += [dict(file="G", part=k, path=str(gp), rows=len(sm), sha256=sha256_file(gp)),
                  dict(file="H", part=k, path=str(hp), rows=len(cnt), sha256=sha256_file(hp))]
        tot["inner_pairs"] += len(fa)
        tot["strip_pairs"] += len(fb)
        tot["strip_weight_sum"] += float(sm.rhpy1_weight[sm.rhpy1_region == "strip_4p55_to_4p75"].sum())
        tot["atoms"] += len(cnt)
        tot["smoothed_count_sum"] += float(cnt.rhpy1_smoothed_count.sum())
        log(f"post-hoc smoothing part {k}: {len(fa)} inner + {len(fb)} strip pairs -> {gp.name}")
    combined = {f: _combine(sorted(d.glob("*.parquet")), out / f"{name}.csv", cfg.get("COMBINED_CSV_MAX_GB", 2.0))
                for f, d, name in (("G", gdir, FILE_G), ("H", hdir, FILE_H))}
    atomic_to_csv(pd.DataFrame(index), out / "INDEX_rhpy1_smoothed.csv")
    atomic_to_csv(pd.DataFrame(checks), out / "rhpy1_smoothed_checks.csv")
    summary = dict(mode_applied=mode, mode_frozen_on_S2=chosen, mode_is_S2_selection=(mode == chosen),
                   wbar=fz["wbar"], midpoint_weight=fz["midpoint_weight"], switch_kind=fz["switch_kind"],
                   **tot, mean_strip_weight=tot["strip_weight_sum"] / max(tot["strip_pairs"], 1),
                   mean_atom_smoothed_count=tot["smoothed_count_sum"] / max(tot["atoms"], 1),
                   bundle_sha256=fz.get("bundle_sha256"), source="sequence_only_predictions (Files A + B)",
                   combined_csvs=combined,
                   note="inner (<= 4.55 A) neighbours keep weight 1; strip neighbours get the smoothed weight")
    atomic_write_json(out / "rhpy1_smoothed_summary.json", summary)
    write_schema(out, summary)
    return summary


def _combine(parts, target, max_gb):
    """Single CSV from the parquet parts when small enough (else use the parts + INDEX)."""
    import os
    est_gb = sum(p.stat().st_size for p in parts) * 8 / 1024 ** 3
    if not parts or est_gb > max_gb:
        return dict(path=None, estimated_gb=est_gb, written=False)
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq
    tmp = Path(str(target) + ".tmp")
    writer, schema = None, None
    for p in parts:
        t = pq.read_table(str(p))
        if t.num_rows == 0:
            continue
        if writer is None:
            schema = t.schema
            writer = pacsv.CSVWriter(str(tmp), schema)
        writer.write_table(t if t.schema.equals(schema) else t.select(schema.names).cast(schema))
    if writer is None:
        return dict(path=None, estimated_gb=est_gb, written=False)
    writer.close()
    os.replace(tmp, target)
    return dict(path=str(target), estimated_gb=est_gb, written=True)


def write_schema(out, summary):
    lines = [
        "# rHpy1 post-prediction smoothing -- Files G and H", "",
        f"Strip-weight mode applied: **{summary['mode_applied']}** (frozen on S2 validation: "
        f"{summary['mode_frozen_on_S2']}); S2 strip-mean weight wbar = {summary['wbar']:.4f}; "
        f"midpoint w(4.65 A) = {summary['midpoint_weight']:.4f}.", "",
        "* inner neighbours (File A, predicted d <= 4.55 A): `rhpy1_weight` = 1 (used as-is, like rHpy1)",
        "* strip neighbours (File B, predicted 4.55 < d <= 4.75 A): `rhpy1_weight` = smoothed strip weight",
        "* every other atom pair: weight 0 (not listed)", "",
        f"## File G `{FILE_G}` -- one row per neighbour pair (A + B rows)",
        "Columns as in Files A/B plus `rhpy1_region`, `rhpy1_weight`, `rhpy1_strip_mode`.", "",
        f"## File H `{FILE_H}` -- one row per canonical heavy atom (zero-neighbour atoms included)",
        "* `n_inner_neighbours`, `n_strip_neighbours`",
        "* `sum_strip_weights` = sum of strip weights",
        "* `rhpy1_smoothed_count` = n_inner_neighbours + sum_strip_weights  (the smoothed neighbour count)",
        "* `count_hard_4p55`, `count_hard_4p75` = unsmoothed counts at the two cut-offs (for comparison)", "",
        "These are SEQUENCE-DERIVED predictions (no S4 coordinates). See README_SMOOTHING_METHOD.md, section "
        "'Post-prediction smoothing'."]
    (Path(out) / "SCHEMA_rhpy1_smoothed.md").write_text("\n".join(lines) + "\n")
