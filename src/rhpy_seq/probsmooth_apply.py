"""Probabilistic smoothing of predicted annular-strip neighbours -- SEQUENCE-ONLY part.

Runs AFTER contact prediction.  Inputs are the per-chain S4 prediction files written by
predict.s4_predict (never modified here), the frozen contact bundle and the frozen smoothing
bundle produced by probsmooth.freeze_probabilistic_smoothing (S2 only).  This module must not
import labels / datasets / pipeline / selection (checked by sanity.check_inference_isolation).

Weights (fixed-cutoff adaptation of Bandyopadhyay & Mehler 2008, Eq. 2):
    t = (d - 4.55)/0.20,  w(d) = 1 - 3t^2 + 2t^3 on (4.55, 4.75);  1 for d <= 4.55;  0 for d >= 4.75
Strip bins k = 1..4: (4.55,4.60], (4.60,4.65], (4.65,4.70], (4.70,4.75]
Exact bin-averaged weights  wbar_k = (1/h) * integral_bin w(d) dd  = 121/128, 87/128, 41/128, 7/128.

Final rHpy1 weight of a HARD-SELECTED neighbour (the contact region assignment is never changed):
    inner (predicted d <= 4.55):          1.0 exactly
    strip (predicted 4.55 < d <= 4.75):   E[w | strip, x] of the method selected on S2 validation
                                          (A: S2 mean; B: direct regression; D: sum_k q_k wbar_k)
    outside:                              not in the hard lists
Kept separately (never mixed into the hard weights):
    expected_contribution_all_classes = P(inner)*1 + P(strip)*E[w | strip, x] + P(outside)*0
"""
from __future__ import annotations

import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .atomfeat import D1_CATEGORICAL, D1_NAMES, d1_features, resatom_codes_for_sequence
from .chemistry import build_chain_atom_table
from .config import P
from .io_utils import (atomic_to_csv, atomic_to_parquet, atomic_write_json, npz_member, read_json, safe_name,
                       sha256_file, signature_of)
from .switching import R_INNER, R_OUTER, switching_weight

PS_VERSION = "probabilistic_strip_smoothing_v1"
FEATURE_NAMES = list(D1_NAMES) + ["p_in", "p_tr", "p_le_4p75", "frac_inner", "res_c25", "res_c45", "ew_frozen",
                                  "ew_strip_implied"]
CATEGORICAL = list(D1_CATEGORICAL)
METHODS = ("A", "B", "D")
FILES = dict(A="S4_neighbours_0_to_4p55", B="S4_neighbours_4p55_to_4p75", C="S4_annular_distance_distribution",
             D="S4_rhpy1_weighted_neighbours", E="S4_rhpy1_atomwise_neighbours")
REUSABLE_PREDICTION_KINDS = ("current_v2", "legacy_v1", "adopted_equivalent")


# ----------------------------------------------------------------------------
# Analytic switching-function quantities
# ----------------------------------------------------------------------------

def bin_edges(n_bins=4):
    return np.linspace(R_INNER, R_OUTER, n_bins + 1)


def _antiderivative(t, kind):
    t = np.asarray(t, dtype=np.float64)
    if kind == "charmm_cubic":            # w = 1 - 3t^2 + 2t^3
        return t - t ** 3 + t ** 4 / 2.0
    if kind == "quintic_c2":              # w = 1 - 10t^3 + 15t^4 - 6t^5
        return t - 2.5 * t ** 4 + 3.0 * t ** 5 - t ** 6
    raise ValueError(kind)


def bin_integrated_weights(n_bins=4, kind="charmm_cubic"):
    """wbar_k = (1/h) * integral over bin k of w(d) dd, exact (closed-form antiderivative)."""
    t = np.linspace(0.0, 1.0, n_bins + 1)
    W = _antiderivative(t, kind)
    return (W[1:] - W[:-1]) / np.diff(t)


def bin_of_strip_weight(w, n_bins=4, kind="charmm_cubic"):
    """Strip bin (0..n_bins-1) of a TRUE strip pair from its exact switching weight w(d) in (0, 1).
    w is strictly decreasing on the strip, so d in (e_k, e_k+1]  <=>  w in [w(e_k+1), w(e_k)).
    (Using w avoids the float16 rounding of stored validation distances.)"""
    inner_edges = bin_edges(n_bins)[1:-1]
    w_edges = switching_weight(inner_edges, kind=kind)
    w = np.asarray(w, dtype=np.float64)
    return (w[:, None] < w_edges[None, :]).sum(axis=1).astype(np.int8)


def invert_strip_weight(w, kind="charmm_cubic", iters=60):
    """Distance d in (4.55, 4.75) with w(d) = w (bisection; for plotting validation distances only)."""
    w = np.asarray(w, dtype=np.float64)
    lo = np.full(w.shape, R_INNER)
    hi = np.full(w.shape, R_OUTER)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        big = switching_weight(mid, kind=kind) > w
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------
# Post-prediction features: computable from what every S4 prediction file stores
# ----------------------------------------------------------------------------

def post_features(ra_i, ra_j, sep, p_in, p_tr, res_c25, res_c45, ew):
    """16 features: atom identities + separation (D1) and the frozen models' stored outputs.
    Every input is first rounded to float32 exactly as stored in the S4 parquet files, so S2
    training/validation features and S4 features are computed identically."""
    f32 = lambda x: np.asarray(x, dtype=np.float32).astype(np.float64)   # noqa: E731
    p_in, p_tr, c25, c45, ew = f32(p_in), f32(p_tr), f32(res_c25), f32(res_c45), f32(ew)
    n = len(p_in)
    F = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    F[:, :8] = d1_features(ra_i, ra_j, sep)
    p_le = p_in + p_tr
    F[:, 8] = p_in
    F[:, 9] = p_tr
    F[:, 10] = p_le
    with np.errstate(divide="ignore", invalid="ignore"):
        F[:, 11] = np.where(p_le > 0, p_in / np.maximum(p_le, 1e-12), np.nan)
        F[:, 12] = c25
        F[:, 13] = c45
        F[:, 14] = ew
        F[:, 15] = np.where(p_tr > 1e-6, np.clip((ew - p_in) / np.maximum(p_tr, 1e-6), -0.5, 1.5), np.nan)
    return F


# ----------------------------------------------------------------------------
# Fitted model wrappers (pickled inside the frozen smoothing bundle)
# ----------------------------------------------------------------------------

def _softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class StripBinModel:
    """Method D: q_k = P(d in bin k | 4.55 < d <= 4.75, x).  LightGBM multiclass trained on TRUE strip
    pairs only, then temperature-scaled on a held-out part of the S2 calibration fold."""

    def __init__(self, model, n_bins, temperature=1.0, marginal=None):
        self.model, self.n_bins, self.temperature = model, n_bins, float(temperature)
        self.classes = [int(c) for c in getattr(model, "classes_", range(n_bins))]
        self.marginal = None if marginal is None else np.asarray(marginal, dtype=np.float64)

    def raw_logits(self, F):
        r = np.asarray(self.model.predict(F, raw_score=True), dtype=np.float64)
        if r.ndim == 1:                       # only two classes present (tiny smoke data)
            r = np.c_[np.zeros_like(r), r]
        return r

    def predict_q(self, F, temperature=None):
        T = self.temperature if temperature is None else temperature
        if len(F) == 0:
            return np.zeros((0, self.n_bins))
        p = _softmax(self.raw_logits(F) / T)
        q = np.zeros((len(F), self.n_bins))
        for ci, c in enumerate(self.classes):
            q[:, c] = p[:, ci]
        return q


class StripWeightRegressor:
    """Method B: direct regression of w(d) on x among TRUE strip pairs (cross-entropy objective,
    targets in [0,1]), then isotonic recalibration on the held-out calibration-fold part."""

    def __init__(self, model, iso=None):
        self.model, self.iso = model, iso

    def predict(self, F):
        if len(F) == 0:
            return np.zeros(0)
        g = np.clip(self.model.predict(F), 0.0, 1.0)
        if self.iso is not None:
            g = self.iso.predict(g)
        return np.clip(g, 0.0, 1.0)


def intra_lookup(PS, ra_a, ra_b):
    """Intra-residue strip quantities by residue-type atom pair (S2 FIT label counts, Dirichlet-smoothed)."""
    tab = PS["intra_table"]
    lut_q = PS.get("_intra_lut_q")
    if lut_q is None:
        keys = list(zip(tab.ra_lo.astype(int), tab.ra_hi.astype(int)))
        qcols = [f"q{k + 1}" for k in range(PS["n_bins"])]
        PS["_intra_lut_q"] = lut_q = dict(zip(keys, tab[qcols].to_numpy()))
        PS["_intra_lut_b"] = dict(zip(keys, tab.w_cond_mean.to_numpy()))
    lo = np.minimum(ra_a, ra_b).astype(int)
    hi = np.maximum(ra_a, ra_b).astype(int)
    mq = PS["intra_marginal_q"]
    q = np.array([lut_q.get((x, y), mq) for x, y in zip(lo, hi)], dtype=np.float64).reshape(-1, PS["n_bins"])
    b = np.array([PS["_intra_lut_b"].get((x, y), PS["wbar_A"]) for x, y in zip(lo, hi)], dtype=np.float64)
    known = np.array([(x, y) in lut_q for x, y in zip(lo, hi)], dtype=bool)
    return q, b, known


def strip_estimates(PS, F_inter, inter_mask, ra_a, ra_b):
    """Conditional strip weights for every row: dict with q (n, K), E_A, E_B, E_D (n,)."""
    n = len(inter_mask)
    K = PS["n_bins"]
    wk = np.asarray(PS["bin_weights_analytic"])
    q = np.zeros((n, K))
    eB = np.zeros(n)
    src = np.full(n, "", dtype=object)
    if inter_mask.any():
        q[inter_mask] = PS["D"].predict_q(F_inter)
        eB[inter_mask] = PS["B"].predict(F_inter)
        src[inter_mask] = "inter_residue_model"
    intra = ~inter_mask
    if intra.any():
        qi, bi, known = intra_lookup(PS, ra_a[intra], ra_b[intra])
        q[intra], eB[intra] = qi, bi
        src[intra] = np.where(known, "intra_residue_type_table", "intra_residue_S2_marginal")
    return dict(q=q, E_A=np.full(n, PS["wbar_A"]), E_B=np.clip(eB, 0, 1), E_D=np.clip(q @ wk, 0, 1), source=src)


def load_ps_bundle(path):
    PS = joblib.load(path)
    if PS.get("s4_used_for_any_decision") is not False:
        raise RuntimeError("smoothing bundle does not certify that S4 was unused")
    PS["sha256"] = sha256_file(path)
    return PS


def ps_bundle_path(cfg):
    return P(cfg, "models", "final", "probabilistic_smoothing_bundle.joblib")


# ----------------------------------------------------------------------------
# One S4 chain: all stored pairs with the smoothing columns (prediction columns untouched)
# ----------------------------------------------------------------------------

def _annotation(cfg, uid, L):
    from .export import _annotation as ann     # PDB numbering for display only (never used to predict)
    return ann(cfg, uid, L)


def smooth_chain(cfg, rec, files, PS, contact_sha, kind):
    """rec: S4 record (chain_uid, pdb_id, chain_id, record_index); files: residue_file / atom_pair_file.
    Returns (pairs_df for every stored atom pair, atoms_df for every canonical atom)."""
    seq = npz_member(files["residue_file"], "sequence") or ""
    L = len(seq)
    tab = build_chain_atom_table(seq)
    ri, names, elem, aa = tab["res_idx"], tab["atom_name"], tab["element"], tab["aa"]
    ra = resatom_codes_for_sequence(seq, tab) if len(ri) else np.empty(0, np.int16)
    st = pd.read_parquet(files["atom_pair_file"])
    uid = rec.chain_uid
    rn, ic = _annotation(cfg, uid, L)
    pos1 = (ri + 1).astype(str)
    atom_uid = np.char.add(np.char.add(f"{uid}|", pos1), np.char.add("|", names.astype(str))).astype(object)
    a = st.atom_i.to_numpy().astype(np.int64)
    b = st.atom_j.to_numpy().astype(np.int64)
    inter = st.scope.to_numpy() == 0
    sep = (ri[b] - ri[a]).astype(np.int64) if len(a) else np.empty(0, np.int64)
    p_in = st.p_in.to_numpy(dtype=np.float64)
    p_tr = st.p_tr.to_numpy(dtype=np.float64)
    region = st.region.to_numpy().astype(np.int8)
    F = post_features(ra[a[inter]], ra[b[inter]], sep[inter], p_in[inter], p_tr[inter],
                      st.res_c25.to_numpy()[inter], st.res_c45.to_numpy()[inter], st.ew.to_numpy()[inter])
    est = strip_estimates(PS, F, inter, ra[a] if len(a) else np.empty(0, int), ra[b] if len(b) else np.empty(0, int))
    S = PS["selected_method"]
    final = est[f"E_{S}"]
    hard = np.where(region == 1, 1.0, np.where(region == 2, final, 0.0))
    tag = np.char.add(np.char.add(pos1, ":"), names.astype(str))
    pair_id = (np.char.add(np.char.add(f"{uid}|", tag[a]), np.char.add("|", tag[b])) if len(a)
               else np.empty(0, dtype=str)).astype(object)
    p_le = np.clip(p_in + p_tr, 0, 1)
    wk = np.asarray(PS["bin_weights_analytic"])
    pairs = pd.DataFrame({
        "chain_uid": uid, "pdb_id": rec.pdb_id, "chain_id": rec.chain_id, "s4_record_index": int(rec.record_index),
        "pair_id": pair_id, "pair_scope": np.where(inter, "inter_residue", "intra_residue"),
        "interaction_scope": "intrachain",
        "res_i_idx0": ri[a], "res_i_seqpos1": ri[a] + 1, "res_i_aa": aa[a], "res_i_pdb_resnum": rn[ri[a]],
        "res_i_pdb_icode": ic[ri[a]], "atom_i": names[a], "element_i": elem[a], "atom_i_uid": atom_uid[a],
        "res_j_idx0": ri[b], "res_j_seqpos1": ri[b] + 1, "res_j_aa": aa[b], "res_j_pdb_resnum": rn[ri[b]],
        "res_j_pdb_icode": ic[ri[b]], "atom_j": names[b], "element_j": elem[b], "atom_j_uid": atom_uid[b],
        "seq_separation": sep,
        "residue_p_le_4p55": st.res_c25.to_numpy(), "residue_p_le_4p75": st.res_c45.to_numpy(),
        "p_inner_le_4p55": p_in, "p_outer_le_4p75": p_le, "p_strip_4p55_4p75": p_tr,
        "p_outside_gt_4p75": np.clip(1.0 - p_le, 0, 1),
        "predicted_region": np.array(["outside_not_listed", "inner_0_to_4p55", "strip_4p55_to_4p75"])[region],
        "region_code": region,
    })
    for k in range(PS["n_bins"]):
        pairs[f"q_bin{k + 1}"] = est["q"][:, k]
    for k in range(PS["n_bins"]):
        pairs[f"w_bin{k + 1}"] = float(wk[k])
    pairs["E_w_strip_A_mean"] = est["E_A"]
    pairs["E_w_strip_B_regression"] = est["E_B"]
    pairs["E_w_strip_D_bins"] = est["E_D"]
    pairs["final_expected_switch_weight"] = final
    pairs["rhpy1_weight"] = hard
    pairs["weight_rule"] = np.where(region == 1, "inner_fixed_1", np.where(region == 2, f"strip_method_{S}", "not_listed"))
    pairs["expected_contribution_all_classes"] = np.clip(p_in + p_tr * final, 0, 1)
    pairs["strip_estimate_source"] = est["source"]
    pairs["selected_method"] = S
    pairs["contact_bundle_sha256"] = contact_sha
    pairs["prediction_file_schema"] = kind
    pairs["smoothing_bundle_sha256"] = PS["sha256"]
    pairs["smoothing_version"] = PS_VERSION
    pairs["prediction_source"] = "sequence_only_model (no structure used)"
    atoms = pd.DataFrame({"chain_uid": uid, "pdb_id": rec.pdb_id, "chain_id": rec.chain_id,
                          "s4_record_index": int(rec.record_index), "atom_index": np.arange(len(ri)),
                          "atom_uid": atom_uid, "res_idx0": ri, "res_seqpos1": ri + 1, "res_aa": aa,
                          "res_pdb_resnum": rn[ri] if L else np.empty(0, object), "atom_name": names, "element": elem})
    return pairs, atoms


def atomwise(pairs, atoms):
    """File E rows: every atom of the chain, its hard-list neighbours (both directions) and weights."""
    hard = pairs[pairs.region_code > 0]
    out = atoms.copy()
    if len(hard):
        a_uid, b_uid = hard.atom_i_uid.to_numpy(), hard.atom_j_uid.to_numpy()
        w = hard.rhpy1_weight.to_numpy()
        reg = hard.region_code.to_numpy()
        both = pd.DataFrame({"atom_uid": np.r_[a_uid, b_uid], "nb": np.r_[b_uid, a_uid], "w": np.r_[w, w],
                             "inner": np.r_[reg, reg] == 1})
        both["strip"] = ~both.inner
        both["w_strip"] = np.where(both.strip, both.w, 0.0)
        both["lbl"] = np.where(both.inner, "inner", "strip")
        both["w_s"] = np.char.mod("%.6g", both.w.to_numpy())
        both = both.sort_values(["atom_uid", "nb"], kind="stable")
        agg = both.groupby("atom_uid", sort=False).agg(
            n_inner_neighbours=("inner", "sum"), n_strip_neighbours=("strip", "sum"),
            sum_strip_weights=("w_strip", "sum"), rhpy1_weighted_count=("w", "sum"),
            neighbour_atom_uids=("nb", ";".join), neighbour_regions=("lbl", ";".join),
            neighbour_weights=("w_s", ";".join))
        out = out.merge(agg, left_on="atom_uid", right_index=True, how="left")
    allp = pairs
    soft = pd.DataFrame({"atom_uid": np.r_[allp.atom_i_uid.to_numpy(), allp.atom_j_uid.to_numpy()],
                         "e": np.r_[allp.expected_contribution_all_classes.to_numpy(),
                                    allp.expected_contribution_all_classes.to_numpy()]})
    soft = soft.groupby("atom_uid").e.sum().rename("expected_contribution_all_classes_sum")
    out = out.merge(soft, left_on="atom_uid", right_index=True, how="left")
    for c, v in (("n_inner_neighbours", 0), ("n_strip_neighbours", 0), ("sum_strip_weights", 0.0),
                 ("rhpy1_weighted_count", 0.0), ("neighbour_atom_uids", ""), ("neighbour_regions", ""),
                 ("neighbour_weights", ""), ("expected_contribution_all_classes_sum", 0.0)):
        if c not in out:
            out[c] = v
        out[c] = out[c].fillna(v)
    out["n_inner_neighbours"] = out.n_inner_neighbours.astype(int)
    out["n_strip_neighbours"] = out.n_strip_neighbours.astype(int)
    out = out.drop(columns=["atom_index"])
    out["prediction_source"] = "sequence_only_model (no structure used)"
    return out


def file_tables(pairs, atoms, file_c_scope="strip"):
    ids = ["chain_uid", "pdb_id", "chain_id", "s4_record_index", "pair_id", "pair_scope", "interaction_scope",
           "res_i_idx0", "res_i_seqpos1", "res_i_aa", "res_i_pdb_resnum", "res_i_pdb_icode", "atom_i", "element_i",
           "atom_i_uid", "res_j_idx0", "res_j_seqpos1", "res_j_aa", "res_j_pdb_resnum", "res_j_pdb_icode", "atom_j",
           "element_j", "atom_j_uid", "seq_separation"]
    probs = ["p_inner_le_4p55", "p_outer_le_4p75", "p_strip_4p55_4p75", "p_outside_gt_4p75"]
    prov = ["selected_method", "contact_bundle_sha256", "prediction_file_schema", "smoothing_bundle_sha256",
            "smoothing_version", "prediction_source"]
    qcols = [c for c in pairs.columns if c.startswith("q_bin")]
    wcols = [c for c in pairs.columns if c.startswith("w_bin")]
    inner = pairs[pairs.region_code == 1]
    strip = pairs[pairs.region_code == 2]
    hard = pairs[pairs.region_code > 0]
    A = inner[ids + probs + ["predicted_region", "rhpy1_weight", "weight_rule"] + prov]
    B = strip[ids + probs + ["predicted_region", "final_expected_switch_weight", "rhpy1_weight", "weight_rule"] + prov]
    csrc = strip if file_c_scope == "strip" else pairs
    C = csrc[ids + probs + ["predicted_region"] + qcols + wcols +
             ["E_w_strip_A_mean", "E_w_strip_B_regression", "E_w_strip_D_bins", "final_expected_switch_weight",
              "expected_contribution_all_classes", "strip_estimate_source"] + prov]
    D = hard[ids + probs + ["predicted_region", "rhpy1_weight", "weight_rule", "expected_contribution_all_classes"]
             + prov]
    E = atomwise(pairs, atoms)
    return dict(A=A, B=B, C=C, D=D, E=E)


# ----------------------------------------------------------------------------
# Incremental, restart-safe processing of the S4 chains completed so far
# ----------------------------------------------------------------------------

def _out(cfg):
    return P(cfg, "s4_probabilistic_smoothing")


def _part_path(cfg, f, k):
    return _out(cfg) / f"{FILES[f]}_parts" / f"{FILES[f]}_part{k:04d}.parquet"


def process_completed_chains(cfg, log, s4, contact_bundle_path=None, max_shards=None):
    """Smooth every S4 chain whose prediction files are complete; write Files A-E by shard
    (shard k = S4 FASTA records [k*SHARD_CHAINS, (k+1)*SHARD_CHAINS)).  A shard is rewritten only
    when its set of completed chains (or the bundles) changed, so re-running after a disconnect
    continues where it stopped and reproduces identical files.  Prediction files are only READ."""
    from .resume import completed_s4_chains
    contact_bundle_path = contact_bundle_path or P(cfg, "models", "final", "frozen_bundle.joblib")
    contact_sha = sha256_file(contact_bundle_path)
    PS = load_ps_bundle(ps_bundle_path(cfg))
    if PS["contact_bundle_sha256"] != contact_sha:
        raise RuntimeError("the smoothing bundle was frozen for a different contact bundle; re-run the S2 smoothing cell")
    comp = completed_s4_chains(cfg, s4, contact_sha)
    ok = comp[comp.status.isin(REUSABLE_PREDICTION_KINDS)].merge(
        s4[["chain_uid", "pdb_id", "chain_id", "record_index"]], on="chain_uid", how="left")
    shard_size = int(cfg["SHARD_CHAINS"])
    ok["shard"] = ok.record_index // shard_size
    idx_path = _out(cfg) / "INDEX_probabilistic_smoothing.csv"
    index = pd.read_csv(idx_path) if idx_path.exists() else pd.DataFrame(
        columns=["file", "name", "part", "path", "rows", "chains", "shard_signature", "sha256", "written_at"])
    max_shards = max_shards if max_shards is not None else cfg.get("PS_MAX_SHARDS_PER_RUN")
    written = skipped = 0
    t0 = time.time()
    for k, grp in ok.groupby("shard", sort=True):
        grp = grp.sort_values("record_index")
        sig = signature_of({"ps": PS["sha256"], "contact": contact_sha, "scope_c": cfg.get("PS_FILE_C_SCOPE", "strip"),
                            "chains": [[r.chain_uid, r.signature, int(r.npz_size), int(r.npz_mtime),
                                        int(r.parquet_size), int(r.parquet_mtime)] for r in grp.itertuples()]})
        prev = index[index.part == k]
        if len(prev) == len(FILES) and (prev.shard_signature == sig).all() and \
                all(Path(p).exists() for p in prev.path):
            skipped += 1
            continue
        if max_shards is not None and written >= max_shards:
            log(f"probabilistic smoothing: stopping after {written} shard(s) (PS_MAX_SHARDS_PER_RUN)")
            break
        acc = {f: [] for f in FILES}
        for r in grp.itertuples():
            pairs, atoms = smooth_chain(cfg, r, dict(residue_file=r.residue_file, atom_pair_file=r.atom_pair_file),
                                        PS, contact_sha, r.status)
            for f, df in file_tables(pairs, atoms, cfg.get("PS_FILE_C_SCOPE", "strip")).items():
                acc[f].append(df)
        rows = []
        for f in FILES:
            df = pd.concat(acc[f], ignore_index=True)
            p = _part_path(cfg, f, k)
            atomic_to_parquet(df, p)
            if cfg.get("PS_EXPORT_CSV"):
                atomic_to_csv(df, p.with_name(p.name.replace(".parquet", ".csv.gz")), gzip_output=True)
            rows.append(dict(file=f, name=FILES[f], part=int(k), path=str(p), rows=int(len(df)), chains=int(len(grp)),
                             shard_signature=sig, sha256=sha256_file(p), written_at=time.strftime("%Y-%m-%d %H:%M:%S")))
        index = pd.concat([index[index.part != k], pd.DataFrame(rows)], ignore_index=True).sort_values(["part", "file"])
        atomic_to_csv(index, idx_path)            # after EVERY shard: a disconnect loses at most one shard
        written += 1
        log(f"probabilistic smoothing shard {k}: {len(grp)} chains -> Files A-E "
            f"({time.time() - t0:.0f}s, {written} written, {skipped} unchanged)")
    summary = summarize(cfg, s4, comp, index, PS, contact_sha)
    return index, summary


def summarize(cfg, s4, comp, index, PS, contact_sha):
    out = _out(cfg)
    counts = comp.status.value_counts().to_dict() if len(comp) else {}
    tot = {f: int(index[index.file == f].rows.sum()) for f in FILES} if len(index) else {}
    s = dict(smoothing_version=PS_VERSION, selected_method=PS["selected_method"],
             bin_edges_A=list(map(float, bin_edges(PS["n_bins"]))),
             bin_integrated_weights=list(map(float, PS["bin_weights_analytic"])), wbar_A=float(PS["wbar_A"]),
             s4_records=int(len(s4)), s4_prediction_file_status=counts,
             chains_in_outputs=int(index[index.file == "A"].chains.sum()) if len(index) else 0,
             rows_per_file=tot, contact_bundle_sha256=contact_sha, smoothing_bundle_sha256=PS["sha256"],
             interaction_scope="intrachain only (interchain contacts are NOT predicted)",
             note="Only chains whose S4 prediction is complete are included; re-run to add newly completed chains.",
             updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_write_json(out / "probabilistic_smoothing_summary.json", s)
    (out / "SCHEMA_probabilistic_smoothing.md").write_text(schema_markdown(PS))
    return s


def zip_outputs(cfg, log):
    """One ZIP per file (parts + INDEX + SCHEMA + summary), rebuilt only when the INDEX changed."""
    out = _out(cfg)
    idx = out / "INDEX_probabilistic_smoothing.csv"
    if not idx.exists():
        raise FileNotFoundError("no outputs yet: run process_completed_chains first")
    zdir = out / "zips"
    zdir.mkdir(parents=True, exist_ok=True)
    isha = sha256_file(idx)
    state = read_json(zdir / "zip_state.json", {}) or {}
    made = []
    common = [idx, out / "SCHEMA_probabilistic_smoothing.md", out / "probabilistic_smoothing_summary.json"]
    for f, name in FILES.items():
        zp = zdir / f"{name}.zip"
        if zp.exists() and state.get(name) == isha:
            made.append(str(zp))
            continue
        tmp = zp.with_name(zp.name + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
            for p in sorted((out / f"{name}_parts").glob("*")):
                z.write(p, f"{name}_parts/{p.name}")
            for p in common:
                if p.exists():
                    z.write(p, p.name)
        tmp.replace(zp)
        state[name] = isha
        made.append(str(zp))
    atomic_write_json(zdir / "zip_state.json", state)
    log(f"ZIP archives in {zdir}")
    return made


SCHEMA_COLUMNS = [
    ("chain_uid / pdb_id / chain_id / s4_record_index", "S4 FASTA identifiers (record_index = 0-based FASTA order)"),
    ("pair_id", "chain|res_i:atom_i|res_j:atom_j (1-based residue positions)"),
    ("pair_scope", "inter_residue (hierarchical model) or intra_residue (S2 residue-type prior); ALL stored pairs are "
                   "kept (no functional-group exclusion at atom level)"),
    ("interaction_scope", "always 'intrachain' -- interchain contacts are NOT predicted"),
    ("res_*_idx0 / res_*_seqpos1 / res_*_aa / res_*_pdb_resnum / res_*_pdb_icode", "residue of each atom; PDB numbering "
                                                                                   "is a display annotation only"),
    ("atom_* / element_* / atom_*_uid", "canonical heavy atom generated from the sequence; uid = chain|pos1|atom"),
    ("seq_separation", "res_j - res_i (0 = same residue)"),
    ("p_inner_le_4p55", "P(d <= 4.55 A | sequence)  (frozen contact model, unchanged)"),
    ("p_outer_le_4p75", "P(d <= 4.75 A | sequence)"), ("p_strip_4p55_4p75", "P(4.55 < d <= 4.75 A) = outer - inner"),
    ("p_outside_gt_4p75", "1 - p_outer"),
    ("predicted_region", "hard assignment with the frozen S2 thresholds (unchanged by smoothing)"),
    ("q_bin1..q_bin4", "P(d in bin k | strip, sequence): bins (4.55,4.60] (4.60,4.65] (4.65,4.70] (4.70,4.75]; sum to 1"),
    ("w_bin1..w_bin4", "exact bin-averaged switching weights 121/128, 87/128, 41/128, 7/128 (cubic)"),
    ("E_w_strip_A_mean / _B_regression / _D_bins", "E[w | strip, x] by Methods A, B, D (D = sum_k q_k w_bin_k)"),
    ("final_expected_switch_weight", "E[w | strip, x] of the method selected on S2 validation"),
    ("rhpy1_weight", "HARD-list weight: exactly 1.0 for inner neighbours; final_expected_switch_weight for strip ones"),
    ("weight_rule", "inner_fixed_1 or strip_method_<A|B|D>"),
    ("expected_contribution_all_classes", "p_inner*1 + p_strip*E[w|strip] + p_outside*0 -- probability-weighted; NOT "
                                          "used in the hard lists (kept separate on purpose)"),
    ("strip_estimate_source", "inter_residue_model / intra_residue_type_table / intra_residue_S2_marginal"),
    ("contact_bundle_sha256 / prediction_file_schema", "frozen contact models used; S4 file version (legacy_v1, "
                                                        "current_v2 or adopted_equivalent)"),
    ("smoothing_bundle_sha256 / smoothing_version / selected_method", "frozen smoothing models (S2 only)"),
    ("File E: n_inner_neighbours / n_strip_neighbours / sum_strip_weights / rhpy1_weighted_count",
     "per atom, both directions of every hard-listed pair; weighted count = n_inner + sum of strip weights"),
    ("File E: neighbour_atom_uids / neighbour_regions / neighbour_weights", "';'-separated, same order"),
    ("File E: expected_contribution_all_classes_sum", "per-atom sum of the probability-weighted contributions "
                                                     "(separate from the hard count)"),
]


def schema_markdown(PS):
    lines = ["# Probabilistic strip smoothing -- S4 outputs", "",
             f"Selected method (S2 validation): **{PS['selected_method']}**. Bin weights: "
             f"{', '.join(f'{x:.6f}' for x in PS['bin_weights_analytic'])}. S2 mean strip weight (A): "
             f"{PS['wbar_A']:.4f}.", "",
             "| File | Name | Rows |", "|---|---|---|",
             "| A | S4_neighbours_0_to_4p55 | predicted inner pairs, rhpy1_weight = 1 exactly |",
             "| B | S4_neighbours_4p55_to_4p75 | predicted strip pairs with their smoothed weight |",
             "| C | S4_annular_distance_distribution | strip pairs: probabilities, q_bin1..4, w_bin1..4, E[w] |",
             "| D | S4_rhpy1_weighted_neighbours | A + B combined: the rHpy1-ready weighted list |",
             "| E | S4_rhpy1_atomwise_neighbours | every atom (also with 0 neighbours) with neighbours and weights |",
             "", "## Columns", ""]
    lines += [f"* `{c}` -- {d}" for c, d in SCHEMA_COLUMNS]
    lines += ["", "All values are SEQUENCE-DERIVED predictions. No S4 coordinate or distance is used or produced."]
    return "\n".join(lines) + "\n"
