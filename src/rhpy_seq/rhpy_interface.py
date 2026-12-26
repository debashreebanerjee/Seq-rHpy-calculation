"""Integration interface from predicted neighbour lists to rHpy (Bandyopadhyay & Mehler 2008).

SUPERSEDED for the S4 rHpy calculation by menv_tables.py + rhpy_compute.py (+ kaggle_stages.py), which take the
functional groups, Rekker constants and Hpy_s from the MENV server data files and compute Hpy_A, tHpy and rHpy.
This module is kept because the S2 validation code (selection.py) uses its aggregation helpers.

Structural formulation (2008, Eqs. 1-3, as read from the paper; verify against the PDF):
    Hpy_P(A) = sum_{b not in A}  F_b * max_{a in A} d_b(r_ab)                 (Eq. 1, 2)
    tHpy(A)  = f_A * Hpy_P(A) + (1 - f_A) * Hpy_S(A)                         (Eq. 3)
    rHpy(A)  = tHpy(A) / Hpy_S(A)
A = functional group, F_b = Rekker fragmental constant of environment atom/fragment b,
d_b = switching function, f_A = buried fraction, Hpy_S = solvent reference value.

Sequence-only approximation of the max (the expectation of a max is NOT the max of
expectations):
    max_expected            : max_a E[w_ab]            (lower bound of E[max_a w_ab])
    independent_expected_max: E[max_a W_ab] if the W_ab were independent 3-point variables
    sum_upper_bound         : min(1, sum_a E[w_ab])    (upper bound)
Their accuracy is measured on S2 validation structures (unit fragment constants) in
select_and_freeze; the README reports which is closest.

GENUINELY MISSING INPUTS (not fabricated here):
  * Functional-group atom assignments (2008 paper: Table I footnote a + Supplementary Fig. S1)
  * Rekker fragmental constants F_b (2008 paper: Table II of its ref. 18)
  * Hpy_S per functional group (2008 Supplementary Table SII; MD-derived)
  * Buried fraction f_A (2008: GEPOL93 on a structure; sequence-only would need a predictor
    such as E-pRSA, as proposed in the MENV draft -- an additional approximation)
  * Hydrogen-atom treatment (the structural code adds H with CHARMM/NAMD; this project is heavy-atom only)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .chemistry import AA20, BACKBONE_ATOMS, SIDECHAIN_ATOMS

PROVISIONAL_SOURCE = "PROVISIONAL_NOT_FROM_PAPER_backbone_vs_sidechain"


def provisional_groups():
    """A PROVISIONAL stand-in (backbone group + whole side chain) used ONLY to test the
    max-aggregation approximation.  Replace with the paper's Figure S1 groups."""
    rows = []
    for aa in AA20:
        rows.append(dict(residue=aa, group_id="BB", atoms=";".join(BACKBONE_ATOMS), source=PROVISIONAL_SOURCE))
        if SIDECHAIN_ATOMS[aa]:
            rows.append(dict(residue=aa, group_id="SC", atoms=";".join(SIDECHAIN_ATOMS[aa]), source=PROVISIONAL_SOURCE))
    return pd.DataFrame(rows)


def write_templates(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    provisional_groups().to_csv(out / "functional_groups_TEMPLATE.csv", index=False)
    pd.DataFrame(columns=["residue", "atom_or_fragment", "rekker_constant", "source"]).to_csv(
        out / "rekker_constants_TEMPLATE.csv", index=False)
    pd.DataFrame(columns=["residue", "group_id", "hpy_s", "source"]).to_csv(out / "hpys_TEMPLATE.csv", index=False)
    pd.DataFrame(columns=["chain_uid", "seq_position_1based", "group_id", "buried_fraction", "source"]).to_csv(
        out / "buried_fraction_TEMPLATE.csv", index=False)


def group_lookup(groups_df):
    """(residue letter, atom name) -> group id."""
    m = {}
    for r in groups_df.itertuples():
        for a in str(r.atoms).split(";"):
            if a:
                m[(r.residue, a)] = r.group_id
    return m


def expected_max_independent_common_v(p_in, p_tr, v):
    """Closed form of E[max] for independent 3-point variables with a COMMON transition
    weight v:  E = 1 - prod(1-p_in) + v * (prod(1-p_in) - prod(p_out))."""
    p_in = np.clip(np.asarray(p_in, dtype=np.float64), 0, 1)
    p_out = np.clip(1 - p_in - np.asarray(p_tr, dtype=np.float64), 0, 1)
    a = np.prod(1 - p_in)
    b = np.prod(p_out)
    return float(1 - a + v * (a - b))


def aggregate_group_environment(df, v_common):
    """df columns: group_key, env_atom, e_w, p_in, p_tr  (one row per target atom a in group,
    environment atom b).  Returns one row per (group_key, env_atom) with three estimates."""
    g = df.groupby(["group_key", "env_atom"], sort=False)
    out = g.agg(max_expected=("e_w", "max"), sum_e=("e_w", "sum")).reset_index()
    out["sum_upper_bound"] = np.minimum(1.0, out.pop("sum_e"))
    tmp = df.assign(l1=np.log(np.clip(1 - df.p_in, 1e-300, 1)),
                    l2=np.log(np.clip(1 - df.p_in - df.p_tr, 1e-300, 1)))
    s = tmp.groupby(["group_key", "env_atom"], sort=False)[["l1", "l2"]].sum().reset_index()
    a, b = np.exp(s.l1.to_numpy()), np.exp(s.l2.to_numpy())
    s["independent_expected_max"] = 1 - a + v_common * (a - b)
    return out.merge(s[["group_key", "env_atom", "independent_expected_max"]], on=["group_key", "env_atom"])


def hpy_unit_fragment(env_table, method):
    """Sum over environment atoms with F_b = 1 (unit fragment constants)."""
    return env_table.groupby("group_key")[method].sum()


def thpy(hpy_p, hpy_s, buried_fraction):
    return buried_fraction * hpy_p + (1 - buried_fraction) * hpy_s


def rhpy(thpy_value, hpy_s):
    return thpy_value / hpy_s


def compute_sequence_rhpy(neighbours_df, groups_csv, rekker_csv, hpys_csv, buried_csv,
                          aggregation="max_expected", v_common=0.5, weight_col="expected_switch_weight"):
    """Downstream entry point.  Refuses to run with template/missing inputs."""
    missing = []
    for name, p in (("functional groups", groups_csv), ("Rekker constants", rekker_csv),
                    ("Hpy_S values", hpys_csv), ("buried fractions", buried_csv)):
        if p is None or not Path(p).exists() or pd.read_csv(p).empty:
            missing.append(name)
    if missing:
        raise ValueError("Cannot compute rHpy: missing or empty inputs: " + ", ".join(missing) +
                         ". Fill the *_TEMPLATE.csv files from the 2008 paper / supplementary material.")
    groups = pd.read_csv(groups_csv)
    if (groups.get("source", pd.Series(dtype=str)).astype(str) == PROVISIONAL_SOURCE).any():
        raise ValueError("functional group table still contains PROVISIONAL rows; replace with the paper's groups")
    return hpy_from_neighbours(neighbours_df, groups, pd.read_csv(rekker_csv), pd.read_csv(hpys_csv),
                               pd.read_csv(buried_csv), aggregation, v_common, weight_col)


def hpy_from_neighbours(nb, groups, rekker, hpys, buried, aggregation="max_expected", v_common=0.5,
                        weight_col="expected_switch_weight"):
    """Heavy-atom (united-atom) implementation of Eqs. 1-3 on PREDICTED neighbours.

    nb: rows of File C (one row per unordered atom pair, both directions are generated here),
        or rows of File G (post-prediction rHpy1 smoothing) with weight_col="rhpy1_weight" and
        aggregation="max_expected" -- with these deterministic weights max_a s_ab is the exact
        rHpy1 max (inner neighbours 1, strip neighbours the smoothed weight).
    rekker: residue, atom_or_fragment (heavy-atom name; united-atom fragment), rekker_constant.
    hpys: residue, group_id, hpy_s.   buried: chain_uid, seq_position_1based, group_id, buried_fraction.
    Exclusion: environment atoms of the SAME functional-group instance are excluded (B != A).
    """
    gmap = group_lookup(groups)
    F = {(r.residue, r.atom_or_fragment): float(r.rekker_constant) for r in rekker.itertuples()}
    # accepts File C of the export (p_inner_0_4p55 / p_transition_4p55_4p75) and File D of the probabilistic
    # smoothing (p_inner_le_4p55 / p_strip_4p55_4p75; use weight_col="rhpy1_weight")
    pin = nb["p_inner_0_4p55"] if "p_inner_0_4p55" in nb else nb["p_inner_le_4p55"]
    ptr = nb["p_transition_4p55_4p75"] if "p_transition_4p55_4p75" in nb else nb["p_strip_4p55_4p75"]
    a = pd.DataFrame({"chain_uid": nb.chain_uid, "t_res": nb.res_i_idx0, "t_aa": nb.res_i_aa, "t_atom": nb.atom_i,
                      "e_res": nb.res_j_idx0, "e_aa": nb.res_j_aa, "e_atom": nb.atom_j,
                      "e_w": nb[weight_col], "p_in": pin, "p_tr": ptr})
    b = a.rename(columns={"t_res": "e_res", "t_aa": "e_aa", "t_atom": "e_atom",
                          "e_res": "t_res", "e_aa": "t_aa", "e_atom": "t_atom"})
    both = pd.concat([a, b], ignore_index=True)
    both["t_group"] = [gmap.get((x, y)) for x, y in zip(both.t_aa, both.t_atom)]
    both["e_group"] = [gmap.get((x, y)) for x, y in zip(both.e_aa, both.e_atom)]
    both = both[both.t_group.notna()]
    same = (both.t_res == both.e_res) & (both.t_group == both.e_group)
    both = both[~same]
    both["group_key"] = both.chain_uid + "|" + both.t_res.astype(str) + "|" + both.t_group.astype(str)
    both["env_atom"] = both.chain_uid + "|" + both.e_res.astype(str) + "|" + both.e_atom
    env = aggregate_group_environment(both[["group_key", "env_atom", "e_w", "p_in", "p_tr"]], v_common)
    first = both.drop_duplicates("env_atom").set_index("env_atom")
    env["F_b"] = [F.get((first.at[k, "e_aa"], first.at[k, "e_atom"]), np.nan) for k in env.env_atom]
    if env.F_b.isna().any():
        missing = sorted({(first.at[k, "e_aa"], first.at[k, "e_atom"]) for k in env.env_atom[env.F_b.isna()]})[:10]
        raise ValueError(f"Rekker constants missing for environment atoms, e.g. {missing}")
    env["contrib"] = env.F_b * env[aggregation]
    hp = env.groupby("group_key").contrib.sum().rename("hpy_p").reset_index()
    parts = hp.group_key.str.split("|", expand=True)
    hp["chain_uid"], hp["t_res"], hp["group_id"] = parts[0], parts[1].astype(int), parts[2]
    aa_of = both.drop_duplicates("group_key").set_index("group_key").t_aa
    hp["residue"] = hp.group_key.map(aa_of)
    hp = hp.merge(hpys[["residue", "group_id", "hpy_s"]], on=["residue", "group_id"], how="left")
    bf = buried.assign(t_res=buried.seq_position_1based - 1)
    hp = hp.merge(bf[["chain_uid", "t_res", "group_id", "buried_fraction"]], on=["chain_uid", "t_res", "group_id"], how="left")
    hp["thpy"] = thpy(hp.hpy_p, hp.hpy_s, hp.buried_fraction)
    hp["rhpy"] = rhpy(hp.thpy, hp.hpy_s)
    hp["aggregation"] = aggregation
    hp["note"] = "sequence-derived expected microenvironment; heavy atoms only; NaN where inputs are missing"
    return hp


MISSING_INPUTS = [
    "Functional-group atom definitions (Bandyopadhyay & Mehler 2008, Table I footnote a / Supplementary Fig. S1)",
    "Rekker fragmental constants F_b (2008 paper, Table II of its reference 18)",
    "Hpy_S solvent reference values per functional group (2008 Supplementary Table SII)",
    "Buried fraction f per group (GEPOL93 needs a structure; a sequence-based RSA predictor is an extra approximation)",
    "Hydrogen-atom contributions (structural pipeline adds H via CHARMM/NAMD; this project predicts heavy atoms only)",
    "Atom-type-specific switching radii r_m = r_a + 2.275 A (CHARMM vdW radii) if the exact 2008 scheme is wanted",
]
