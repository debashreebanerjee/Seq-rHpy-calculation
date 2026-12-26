"""Predicted neighbour list -> non-redundant functional-group contact list -> Hpy_A -> tHpy -> rHpy.

This is the MENV calculation (env.f + resfsa.f of github.com/debashreebanerjee/menv-server) applied to
PREDICTED heavy-atom neighbours instead of coordinates.

For a functional group A of residue r (groups, Rekker constants and Hpy_s: menv_tables.py):

  1. Atom-pair list.  Every hard-listed atom pair (a, b) with a in A:
         inner  (predicted d <= 4.55 A)          s_ab = 1
         strip  (predicted 4.55 < d <= 4.75 A)   s_ab = E[w(d) | strip, sequence]   (probabilistic smoothing)
  2. Non-redundant list.  An environment atom b that is a neighbour of several atoms of A is counted ONCE,
     with its largest weight  s_b = max_{a in A} s_ab  (MENV: amax(jatm); "inner beats strip").
     Atoms of the group's own residue are not environment atoms (MENV env.f skips ares(jatm) == ares(iatm);
     EXCLUDE="residue").  EXCLUDE="group" keeps the other groups of the same residue.
  3. Hpy_A = sum_b RF_b * s_b                       (RF_b = Rekker fragmental constant of atom b)
  4. tHpy  = BF * Hpy_A + (1 - BF) * Hpy_s           (BF = 1 - RSA of the residue, RSA clipped to [0, 1];
                                                     every group of a residue gets the residue's RSA)
  5. rHpy  = tHpy / Hpy_s

Diagnostics written next to the main result:
  * *_gauss: the strip weight of the MENV Fortran code (exp(-10 * (d - r_m)^2) on the 0.2 A shell, i.e. 1 -> 0.670)
             instead of the cubic switching function, computed exactly from the strip-bin probabilities q_k
             (only where q_bin1..4 are available).
  * *_redundant: the plain double sum  sum_a sum_b RF_b * s_ab  (no de-duplication), to show what the
                 non-redundant list changes.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import menv_tables as MT

from .switching import R_INNER, R_OUTER   # single source of truth for the cut-offs
GAUSS_ALPHA = 10.0          # env.f: alpha = 10., tot = exp(-alpha * rd * rd)
REGION_TEXT = {"inner_0_to_4p55": 1, "strip_4p55_to_4p75": 2, "outside_not_listed": 0, "inner": 1, "strip": 2,
               "transition_4p55_to_4p75": 2, "none": 0}
FILE_F = "S4_group_nonredundant_neighbours"
FILE_G = "S4_group_rhpy_predicted"
RHPY_VERSION = "rhpy_from_predicted_neighbours_v1"


# ----------------------------------------------------------------------------
# strip weights
# ----------------------------------------------------------------------------

def gauss_weight(d, r_m=R_INNER, alpha=GAUSS_ALPHA):
    d = np.asarray(d, dtype=np.float64)
    return np.where(d <= r_m, 1.0, np.where(d <= r_m + 0.2, np.exp(-alpha * (d - r_m) ** 2), 0.0))


def gauss_bin_weights(n_bins=4, alpha=GAUSS_ALPHA, width=0.2):
    """Exact bin averages of exp(-alpha x^2) over x in [k h, (k+1) h], h = width / n_bins."""
    h = width / n_bins
    c = math.sqrt(math.pi / (4 * alpha))
    F = lambda x: c * math.erf(math.sqrt(alpha) * x)        # noqa: E731
    return np.array([(F((k + 1) * h) - F(k * h)) / h for k in range(n_bins)])


def cubic_weight(d):
    d = np.asarray(d, dtype=np.float64)
    t = np.clip((d - R_INNER) / (R_OUTER - R_INNER), 0, 1)
    return np.where(d <= R_INNER, 1.0, np.where(d > R_OUTER, 0.0, 1 - 3 * t ** 2 + 2 * t ** 3))


def region_codes(df):
    if "region_code" in df:
        return df["region_code"].to_numpy().astype(np.int8)
    r = df["predicted_region"].astype(str).map(REGION_TEXT)
    if r.isna().any():
        raise ValueError(f"unknown region labels {sorted(set(df.predicted_region[r.isna()]))[:5]}")
    return r.to_numpy().astype(np.int8)


def pair_weights(D):
    """(region code, cubic weight, gauss weight or NaN) for every row of a File-D-like table."""
    reg = region_codes(D)
    w = D["rhpy1_weight"].to_numpy(dtype=np.float64) if "rhpy1_weight" in D else np.where(reg == 1, 1.0, np.nan)
    if "rhpy1_weight_gauss" in D:
        wg = D["rhpy1_weight_gauss"].to_numpy(dtype=np.float64)
    else:
        qcols = [c for c in D.columns if c.startswith("q_bin")]
        wg = np.full(len(D), np.nan)
        wg[reg == 1] = 1.0
        if qcols:
            gk = gauss_bin_weights(len(qcols))
            Q = D[sorted(qcols, key=lambda c: int(c[5:]))].to_numpy(dtype=np.float64)
            s = reg == 2
            wg[s] = np.clip(np.nan_to_num(Q[s]) @ gk, 0, 1)
    w = np.where(reg == 1, 1.0, np.where(reg == 2, w, 0.0))
    return reg, w, wg


# ----------------------------------------------------------------------------
# non-redundant group neighbour lists (File F)
# ----------------------------------------------------------------------------

def _lookup(keys_a, keys_b, table, default=np.nan):
    """Vectorised dict lookup on (str, str) keys through a categorical code."""
    k = pd.Series(np.char.add(np.char.add(np.asarray(keys_a).astype(str), ":"), np.asarray(keys_b).astype(str)))
    m = {f"{a}:{b}": v for (a, b), v in table.items()}
    cat = k.astype("category")
    cats = list(cat.cat.categories)
    vals = np.empty(len(cats), dtype=object)
    for n, c in enumerate(cats):          # element-wise: tuple values must stay single objects
        vals[n] = m.get(c, default)
    return vals[cat.cat.codes.to_numpy()] if len(cats) else np.empty(0, dtype=object)


def nonredundant_group_lists(D, chain_lengths, exclude="residue", fold_polar_h=True, fold_missing_oxt=True,
                             termini=True):
    """File F: one row per (functional group, environment atom) with the max weight over the group's atoms.

    D: File D rows (or any table with chain_uid, res_i_idx0, res_i_aa, atom_i, res_j_idx0, res_j_aa, atom_j,
       predicted_region / region_code, rhpy1_weight [, q_bin1..4 | rhpy1_weight_gauss]).
    chain_lengths: {chain_uid: sequence length} (terminal Rekker patches)."""
    cols = ["chain_uid", "res_idx0", "res_aa", "group_index", "group_code", "env_res_idx0", "env_res_aa", "env_atom",
            "env_group_index", "env_group_code", "n_target_atoms", "best_region", "weight", "weight_gauss",
            "sum_pair_weights", "rekker_env", "contribution", "contribution_gauss", "contribution_redundant"]
    if len(D) == 0:
        return pd.DataFrame(columns=cols)
    reg, w, wg = pair_weights(D)
    keep = reg > 0
    D = D.loc[keep]
    reg, w, wg = reg[keep], w[keep], wg[keep]
    ch = D["chain_uid"].to_numpy().astype(object)
    ri, rj = D["res_i_idx0"].to_numpy().astype(np.int64), D["res_j_idx0"].to_numpy().astype(np.int64)
    ai, aj = D["res_i_aa"].to_numpy().astype(str), D["res_j_aa"].to_numpy().astype(str)
    ni, nj = D["atom_i"].to_numpy().astype(str), D["atom_j"].to_numpy().astype(str)
    # both directions: target atom t (in the group), environment atom e
    t_ch = np.concatenate([ch, ch])
    t_res, e_res = np.concatenate([ri, rj]), np.concatenate([rj, ri])
    t_aa, e_aa = np.concatenate([ai, aj]), np.concatenate([aj, ai])
    t_at, e_at = np.concatenate([ni, nj]), np.concatenate([nj, ni])
    W, WG, R = np.concatenate([w, w]), np.concatenate([wg, wg]), np.concatenate([reg, reg])
    tg = _lookup(t_aa, t_at, MT.ATOM_GROUP, default=None)
    eg = _lookup(e_aa, e_at, MT.ATOM_GROUP, default=None)
    ok = np.array([x is not None for x in tg]) & np.array([x is not None for x in eg])
    t_gi = np.array([x[0] if x else -1 for x in tg], dtype=np.int16)
    t_gc = np.array([x[1] if x else "" for x in tg], dtype=object)
    e_gi = np.array([x[0] if x else -1 for x in eg], dtype=np.int16)
    e_gc = np.array([x[1] if x else "" for x in eg], dtype=object)
    if exclude == "residue":
        ok &= t_res != e_res
    elif exclude == "group":
        ok &= ~((t_res == e_res) & (t_gi == e_gi))
    else:
        raise ValueError("exclude must be 'residue' or 'group'")
    df = pd.DataFrame({"chain_uid": t_ch[ok], "res_idx0": t_res[ok], "res_aa": t_aa[ok], "group_index": t_gi[ok],
                       "group_code": t_gc[ok], "env_res_idx0": e_res[ok], "env_res_aa": e_aa[ok], "env_atom": e_at[ok],
                       "env_group_index": e_gi[ok], "env_group_code": e_gc[ok], "w": W[ok], "wg": WG[ok],
                       "inner": R[ok] == 1, "t_atom": t_at[ok]})
    if df.empty:
        return pd.DataFrame(columns=cols)
    keys = ["chain_uid", "res_idx0", "group_index", "env_res_idx0", "env_atom"]
    g = df.groupby(keys, sort=True, observed=True)
    out = g.agg(res_aa=("res_aa", "first"), group_code=("group_code", "first"), env_res_aa=("env_res_aa", "first"),
                env_group_index=("env_group_index", "first"), env_group_code=("env_group_code", "first"),
                n_target_atoms=("t_atom", "nunique"), any_inner=("inner", "max"), weight=("w", "max"),
                weight_gauss=("wg", "max"), sum_pair_weights=("w", "sum")).reset_index()
    out["best_region"] = np.where(out.pop("any_inner"), "inner", "strip")
    L = out["chain_uid"].map(chain_lengths).to_numpy(dtype=np.float64)
    if np.isnan(L).any():
        missing = sorted(set(out.chain_uid[np.isnan(L)]))[:5]
        raise ValueError(f"chain length unknown for {missing} (needed for terminal Rekker patches)")
    rk = np.full(len(out), np.nan)
    table = MT.rekker_heavy(fold_polar_h)
    rk[:] = _lookup(out.env_res_aa.to_numpy(), out.env_atom.to_numpy(), table).astype(np.float64)
    if termini:
        er, ea = out.env_res_idx0.to_numpy(), out.env_atom.to_numpy().astype(str)
        rk[(er == 0) & (ea == "N")] = MT.NTER_N_REKKER
        rk[(er == L - 1) & (ea == "O")] = MT.CTER_O_REKKER * (2 if fold_missing_oxt else 1)
    out["rekker_env"] = rk
    out["contribution"] = rk * out.weight.to_numpy()
    out["contribution_gauss"] = rk * out.weight_gauss.to_numpy()
    out["contribution_redundant"] = rk * out.sum_pair_weights.to_numpy()
    return out[cols]


# ----------------------------------------------------------------------------
# Hpy_A, tHpy, rHpy per functional group (File G)
# ----------------------------------------------------------------------------

def rsa_lookup(rsa_map, chain_uid, L):
    """(raw RSA array of length L or NaNs, status)."""
    v = rsa_map.get(chain_uid) if rsa_map is not None else None
    if v is None:
        return np.full(L, np.nan), "rsa_missing"
    v = np.asarray(v, dtype=np.float64)
    if len(v) != L:
        return np.full(L, np.nan), f"rsa_length_mismatch({len(v)}!={L})"
    return v, "ok"


def group_rhpy(F, chains, rsa_map=None, bf_mode="one_minus_rsa"):
    """File G.  F: File F rows of these chains.  chains: DataFrame(chain_uid, pdb_id, chain_id, sequence).
    Every functional group of every chain gets a row (groups without predicted neighbours: Hpy_A = 0)."""
    agg = pd.DataFrame(columns=["chain_uid", "res_idx0", "group_index"])
    if len(F):
        Fx = F.assign(inner=(F.best_region == "inner"), strip=(F.best_region == "strip"))
        agg = Fx.groupby(["chain_uid", "res_idx0", "group_index"], sort=False).agg(
            n_env_atoms=("env_atom", "size"), n_env_inner=("inner", "sum"), n_env_strip=("strip", "sum"),
            sum_env_weight=("weight", "sum"), hpya=("contribution", "sum"),
            hpya_gauss=("contribution_gauss", lambda s: s.sum(min_count=1)),
            hpya_redundant=("contribution_redundant", "sum")).reset_index()
    frames = []
    for r in chains.itertuples():
        seq = str(r.sequence)
        g = MT.chain_groups(seq)
        if g.empty:
            continue
        L = len(seq)
        rsa_raw, st = rsa_lookup(rsa_map, r.chain_uid, L)
        g.insert(0, "chain_uid", r.chain_uid)
        g.insert(1, "pdb_id", getattr(r, "pdb_id", None))
        g.insert(2, "chain_id", getattr(r, "chain_id", None))
        g["res_seqpos1"] = g.res_idx0 + 1
        g["rsa_pred_raw"] = rsa_raw[g.res_idx0.to_numpy()]
        g["rsa_status"] = st
        frames.append(g)
    if not frames:
        return pd.DataFrame()
    G = pd.concat(frames, ignore_index=True)
    G = G.merge(agg, on=["chain_uid", "res_idx0", "group_index"], how="left")
    for c in ("n_env_atoms", "n_env_inner", "n_env_strip"):
        G[c] = G[c].fillna(0).astype(np.int32) if c in G else 0
    for c in ("sum_env_weight", "hpya", "hpya_redundant"):
        G[c] = G[c].fillna(0.0) if c in G else 0.0
    has_gauss = G["hpya_gauss"].notna() if "hpya_gauss" in G else pd.Series(False, index=G.index)
    no_nb = G.n_env_atoms == 0
    G["hpya_gauss"] = np.where(no_nb, 0.0, G.get("hpya_gauss", np.nan))
    rsa = np.clip(G.rsa_pred_raw.to_numpy(dtype=np.float64), 0.0, 1.0)
    G["rsa_pred_clipped"] = rsa
    if bf_mode != "one_minus_rsa":
        raise ValueError("bf_mode must be 'one_minus_rsa'")
    bf = 1.0 - rsa
    G["buried_fraction"] = bf
    hs = G.hpy_s.to_numpy(dtype=np.float64)
    for suf in ("", "_gauss", "_redundant"):
        hp = G[f"hpya{suf}"].to_numpy(dtype=np.float64)
        th = bf * hp + (1 - bf) * hs
        G[f"thpy{suf}"] = th
        G[f"rhpy{suf}"] = th / hs
    G["gauss_variant_available"] = has_gauss | no_nb
    G["rhpy_version"] = RHPY_VERSION
    first = ["chain_uid", "pdb_id", "chain_id", "res_idx0", "res_seqpos1", "res_aa", "group_index", "group_code",
             "group_atoms", "n_env_atoms", "n_env_inner", "n_env_strip", "sum_env_weight", "hpya", "hpy_s",
             "rsa_pred_raw", "rsa_pred_clipped", "buried_fraction", "thpy", "rhpy"]
    rest = [c for c in G.columns if c not in first]
    return G[first + rest]


# ----------------------------------------------------------------------------
# structure ("oracle") neighbour lists, same scheme, true distances -- evaluation only
# ----------------------------------------------------------------------------

def oracle_pairs_from_label(lab, chain_uid):
    """File-D-like rows from a ground-truth label file (pdb_ground_truth/S4/*.npz): inter-residue heavy-atom pairs
    with d <= 4.75 A, exact cubic and Gaussian weights.  Used ONLY to separate scheme error from prediction error."""
    seq = str(lab["sequence"])
    sidx = lab["atom_seq_idx"].astype(np.int64)
    names = lab["atom_name"].astype(str)
    i, j, d = lab["pair_i"].astype(np.int64), lab["pair_j"].astype(np.int64), lab["pair_d"].astype(np.float64)
    reg = np.where(d <= R_INNER, 1, np.where(d <= R_OUTER, 2, 0)).astype(np.int8)
    aa = np.array(list(seq)) if seq else np.empty(0, dtype="U1")
    return pd.DataFrame({"chain_uid": chain_uid, "res_i_idx0": sidx[i], "res_i_aa": aa[sidx[i]], "atom_i": names[i],
                         "res_j_idx0": sidx[j], "res_j_aa": aa[sidx[j]], "atom_j": names[j], "region_code": reg,
                         "rhpy1_weight": cubic_weight(d), "rhpy1_weight_gauss": gauss_weight(d), "distance": d})
