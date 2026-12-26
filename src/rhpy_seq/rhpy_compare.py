"""Compare predicted rHpy (sequence only) with the actual structure-based MENV rHpy, per functional group.

Scores (all on the groups present in both):
  pearson_r, spearman_rho, R2 (1 - SSE/SST), MAE, RMSE, bias (mean predicted - actual), n.
  95 % CIs: bootstrap over PDB entries (chains of one PDB entry are resampled together).
  Per-chain Pearson r (median over chains with >= 10 groups) is reported as well.

Variants compared (rows of metrics_overall.csv):
  predicted            rHpy from the predicted neighbour lists (cubic strip weight)       <- the headline score
  predicted_gauss      same, MENV-Fortran Gaussian strip weight (if strip-bin q's were available)
  predicted_redundant  same, without de-duplicating environment atoms (double sum)
  predicted_actualBF   predicted Hpy_A with the ACTUAL buried fraction (isolates the neighbour-list error)
  oracle_contacts      true heavy-atom contacts (S4 structure, same fixed 4.55/4.75 A scheme) with predicted BF
  oracle_contacts_actualBF   true contacts and actual BF: the ceiling of the fixed-cutoff heavy-atom scheme
  null_rhpy_1          every group behaves like solvent (rHpy = 1)
  cv_calibrated        predicted, linearly re-calibrated per group type in 5-fold CV grouped by PDB (uses actual
                       S4 values of the OTHER folds; reported separately, never the headline)
Targets other than rHpy (Hpy_A, BF, tHpy) are scored where the actual file provides them.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

KEY = ["chain_uid", "res_idx0", "group_index"]


def merge_predicted_actual(G, A):
    """G: File G rows; A: aligned actual rows (entry, res_idx0, group_index, rhpy [, bf, hpyp, thpy, group_code])."""
    a = A.rename(columns={"entry": "chain_uid", "rhpy": "rhpy_actual", "bf": "bf_actual", "hpyp": "hpya_actual",
                          "thpy": "thpy_actual", "hpys": "hpys_actual", "group_code": "group_code_actual"})
    a["group_index"] = pd.to_numeric(a.group_index, errors="coerce")
    a = a.dropna(subset=["group_index"])
    a["group_index"] = a.group_index.astype(int)
    a = a.drop_duplicates(KEY)
    keep = KEY + [c for c in ("rhpy_actual", "bf_actual", "hpya_actual", "thpy_actual", "hpys_actual",
                              "group_code_actual", "res_aa_actual") if c in a]
    g = G.copy()
    g["group_index"] = g.group_index.astype(int)
    m = g.merge(a[keep], on=KEY, how="inner")
    if "group_code_actual" in m:
        gc = m.group_code_actual.astype(str).str.strip().str.upper().replace({"TD": "TO"})
        m["group_code_agrees"] = gc == m.group_code.astype(str)
    return m


# ----------------------------------------------------------------------------
# metrics with PDB-grouped bootstrap (sufficient statistics -> fast)
# ----------------------------------------------------------------------------

def _suff(x, y, groups):
    d = pd.DataFrame({"g": groups, "x": x, "y": y})
    d["xx"], d["yy"], d["xy"] = d.x * d.x, d.y * d.y, d.x * d.y
    d["ae"], d["se"], d["e"] = (d.x - d.y).abs(), (d.x - d.y) ** 2, d.x - d.y
    d["n"] = 1.0
    return d.groupby("g", sort=False)[["n", "x", "y", "xx", "yy", "xy", "ae", "se", "e"]].sum()


def _from_suff(s):
    n, sx, sy, sxx, syy, sxy, sae, sse, se = (s[..., k] for k in range(9))
    vx, vy = sxx - sx * sx / n, syy - sy * sy / n
    cov = sxy - sx * sy / n
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(vx * vy)
        r = np.where((vx > 1e-9 * np.abs(sxx)) & (vy > 1e-9 * np.abs(syy)), r, np.nan)   # constant -> undefined
        return dict(pearson_r=r, MAE=sae / n, RMSE=np.sqrt(sse / n), bias=se / n, R2=1 - sse / vy)


def score(x, y, groups, n_boot=200, seed=0):
    """x predicted, y actual.  Returns dict with point estimates and PDB-bootstrap 95 % CIs."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, groups = x[ok], y[ok], np.asarray(groups)[ok]
    out = dict(n=int(ok.sum()), n_pdb=int(len(set(groups))))
    if out["n"] < 3:
        return out
    S = _suff(x, y, groups)
    tot = S.sum().to_numpy()
    pt = _from_suff(tot)
    out.update({k: float(v) for k, v in pt.items()})
    from scipy.stats import spearmanr
    step = max(1, len(x) // 5_000_000)
    out["spearman_rho"] = (float(spearmanr(x[::step], y[::step]).correlation)
                           if np.std(x) > 0 and np.std(y) > 0 else float("nan"))
    if n_boot and len(S) > 1:
        rng = np.random.default_rng(seed)
        M = S.to_numpy()
        W = rng.multinomial(len(M), np.full(len(M), 1 / len(M)), size=n_boot).astype(np.float64)
        B = W @ M
        bs = _from_suff(B)
        for k in ("pearson_r", "MAE", "RMSE", "R2"):
            v = bs[k][np.isfinite(bs[k])]
            if len(v):
                out[f"{k}_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


def per_chain_r(m, pred, act="rhpy_actual", min_groups=10):
    rows = []
    for c, g in m.groupby("chain_uid", sort=False):
        x, y = g[pred].to_numpy(np.float64), g[act].to_numpy(np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= min_groups and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
            rows.append(dict(chain_uid=c, n_groups=int(ok.sum()), pearson_r=float(np.corrcoef(x[ok], y[ok])[0, 1]),
                             MAE=float(np.mean(np.abs(x[ok] - y[ok])))))
    return pd.DataFrame(rows)


def cv_calibrate(m, pred="rhpy", act="rhpy_actual", by="group_code", k=5, seed=0):
    """Out-of-fold linear recalibration act ~ a + b * pred per group type; folds grouped by PDB entry."""
    out = np.full(len(m), np.nan)
    pdbs = np.array(sorted(m.pdb_id.astype(str).unique()))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(pdbs, rng.permutation(len(pdbs)) % k))
    fold = m.pdb_id.astype(str).map(fold_of).to_numpy()
    x, y = m[pred].to_numpy(np.float64), m[act].to_numpy(np.float64)
    cat = m[by].astype(str).to_numpy()
    for f in range(k):
        tr, te = fold != f, fold == f
        for c in np.unique(cat[te]):
            a = tr & (cat == c) & np.isfinite(x) & np.isfinite(y)
            b = te & (cat == c)
            if a.sum() >= 20 and np.std(x[a]) > 0:
                slope, icpt = np.polyfit(x[a], y[a], 1)
                out[b] = icpt + slope * x[b]
            elif a.sum() > 0:
                out[b] = np.mean(y[a])
    return out


VARIANTS = [("predicted", "rhpy"), ("predicted_gauss", "rhpy_gauss"), ("predicted_redundant", "rhpy_redundant"),
            ("predicted_actualBF", "rhpy_pred_hpya_actual_bf"), ("oracle_contacts", "rhpy_oracle"),
            ("oracle_contacts_actualBF", "rhpy_oracle_actual_bf"), ("null_rhpy_1", "rhpy_null"),
            ("cv_calibrated", "rhpy_cv_calibrated")]


def add_derived_columns(m, k_cv=5, seed=0):
    m = m.copy()
    m["rhpy_null"] = 1.0
    if "bf_actual" in m and m.bf_actual.notna().any():
        bf = m.bf_actual.clip(0, 1)
        m["rhpy_pred_hpya_actual_bf"] = (bf * m.hpya + (1 - bf) * m.hpy_s) / m.hpy_s
        if "hpya_oracle" in m:
            m["rhpy_oracle_actual_bf"] = (bf * m.hpya_oracle + (1 - bf) * m.hpy_s) / m.hpy_s
    if m.pdb_id.nunique() >= k_cv:
        m["rhpy_cv_calibrated"] = cv_calibrate(m, k=k_cv, seed=seed)
    return m


def compare(m, n_boot=200, seed=0, log=print):
    """Returns dict of DataFrames (overall, by group type, by residue, by RSA bin, per chain, other targets)."""
    m = add_derived_columns(m, seed=seed)
    g = m.pdb_id.astype(str).to_numpy()
    rows = []
    for name, col in VARIANTS:
        if col in m and m[col].notna().any():
            rows.append(dict(variant=name, column=col, target="rhpy", **score(m[col], m.rhpy_actual, g, n_boot, seed)))
    overall = pd.DataFrame(rows)
    targets = []
    for tgt, pc, ac in (("hpya", "hpya", "hpya_actual"), ("buried_fraction", "buried_fraction", "bf_actual"),
                        ("thpy", "thpy", "thpy_actual"), ("hpya_oracle", "hpya_oracle", "hpya_actual")):
        if ac in m and pc in m and m[ac].notna().any():
            targets.append(dict(target=tgt, predicted_column=pc, actual_column=ac, **score(m[pc], m[ac], g, n_boot, seed)))
    by_group = []
    for c, gg in m.groupby("group_code"):
        by_group.append(dict(group_code=c, **score(gg.rhpy, gg.rhpy_actual, gg.pdb_id.astype(str), 0)))
    by_res = []
    for (aa, c), gg in m.groupby(["res_aa", "group_code"]):
        by_res.append(dict(res_aa=aa, group_code=c, **score(gg.rhpy, gg.rhpy_actual, gg.pdb_id.astype(str), 0)))
    bins = pd.cut(m.rsa_pred_clipped, [-0.01, 0.05, 0.2, 0.4, 0.6, 1.0], labels=["0-0.05", "0.05-0.2", "0.2-0.4",
                                                                                 "0.4-0.6", "0.6-1"])
    by_rsa = []
    for b, gg in m.groupby(bins, observed=True):
        by_rsa.append(dict(predicted_rsa_bin=str(b), **score(gg.rhpy, gg.rhpy_actual, gg.pdb_id.astype(str), 0)))
    pc = per_chain_r(m, "rhpy")
    res = dict(overall=overall, other_targets=pd.DataFrame(targets), by_group_type=pd.DataFrame(by_group),
               by_residue_and_group=pd.DataFrame(by_res), by_predicted_rsa=pd.DataFrame(by_rsa), per_chain=pc)
    head = overall[overall.variant == "predicted"]
    summary = dict(
        n_groups_compared=int(len(m)), n_chains_compared=int(m.chain_uid.nunique()),
        n_pdb_entries=int(m.pdb_id.nunique()),
        headline=(head.iloc[0][["pearson_r", "spearman_rho", "R2", "MAE", "RMSE", "bias"]].to_dict()
                  if len(head) else {}),
        headline_ci95={k: head.iloc[0].get(k) for k in ("pearson_r_ci95", "MAE_ci95")} if len(head) else {},
        per_chain_pearson_median=float(pc.pearson_r.median()) if len(pc) else None,
        per_chain_pearson_iqr=[float(pc.pearson_r.quantile(.25)), float(pc.pearson_r.quantile(.75))] if len(pc) else None,
        group_code_agreement=float(m.group_code_agrees.mean()) if "group_code_agrees" in m else None,
        variants={r.variant: dict(pearson_r=r.pearson_r, MAE=r.MAE) for r in overall.itertuples() if "pearson_r" in overall},
    )
    res["summary"] = summary
    log("rHpy comparison: " + json.dumps(summary["headline"], default=float))
    return res, m


def figures(m, out_dir, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    x, y = m.rhpy.to_numpy(np.float64), m.rhpy_actual.to_numpy(np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() > 10:
        lo, hi = np.percentile(np.r_[x[ok], y[ok]], [0.5, 99.5])
        fig, ax = plt.subplots(figsize=(6, 5.5))
        hb = ax.hexbin(x[ok], y[ok], gridsize=80, extent=(lo, hi, lo, hi), bins="log", cmap="viridis", mincnt=1)
        ax.plot([lo, hi], [lo, hi], color="0.3", lw=1, ls="--")
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        ax.set_xlabel("predicted rHpy (sequence only)")
        ax.set_ylabel("actual rHpy (MENV, structure)")
        ax.set_title(f"All functional groups: n = {ok.sum():,}, Pearson r = {r:.3f}")
        fig.colorbar(hb, ax=ax, label="groups (log)")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"rhpy_predicted_vs_actual.{ext}", dpi=200)
        plt.close(fig)
        made.append(str(out / "rhpy_predicted_vs_actual.png"))
    codes = sorted(m.group_code.astype(str).unique())
    rs = [np.corrcoef(g.rhpy, g.rhpy_actual)[0, 1] if len(g) > 2 and g.rhpy.std() > 0 else np.nan
          for c in codes for g in [m[m.group_code == c].dropna(subset=["rhpy", "rhpy_actual"])]]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(codes, rs, color="#4C72B0")
    ax.set_ylabel("Pearson r")
    ax.set_xlabel("functional group type (MENV code)")
    ax.set_title("Predicted vs actual rHpy by group type")
    ax.axhline(0, color="0.5", lw=0.8)
    fig.tight_layout()
    fig.savefig(out / "rhpy_r_by_group_type.png", dpi=200)
    plt.close(fig)
    made.append(str(out / "rhpy_r_by_group_type.png"))
    pc = per_chain_r(m, "rhpy")
    if len(pc):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(pc.pearson_r, bins=40, color="#55A868")
        ax.axvline(pc.pearson_r.median(), color="k", ls="--", lw=1, label=f"median {pc.pearson_r.median():.3f}")
        ax.set_xlabel("per-chain Pearson r (predicted vs actual rHpy)")
        ax.set_ylabel("chains")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "rhpy_per_chain_r.png", dpi=200)
        plt.close(fig)
        made.append(str(out / "rhpy_per_chain_r.png"))
    if "hpya_actual" in m and m.hpya_actual.notna().any():
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
        for ax, (pc_, ac, lab) in zip(axs, (("hpya", "hpya_actual", "Hpy_A (protein environment)"),
                                            ("buried_fraction", "bf_actual", "buried fraction (1 - RSA)"))):
            if ac not in m:
                continue
            xx, yy = m[pc_].to_numpy(np.float64), m[ac].to_numpy(np.float64)
            k = np.isfinite(xx) & np.isfinite(yy)
            if k.sum() > 10:
                ax.hexbin(xx[k], yy[k], gridsize=70, bins="log", cmap="magma", mincnt=1)
                ax.set_title(f"{lab}: r = {np.corrcoef(xx[k], yy[k])[0, 1]:.3f}")
                ax.set_xlabel("predicted")
                ax.set_ylabel("actual")
        fig.tight_layout()
        fig.savefig(out / "hpya_and_bf_predicted_vs_actual.png", dpi=200)
        plt.close(fig)
        made.append(str(out / "hpya_and_bf_predicted_vs_actual.png"))
    log(f"figures: {len(made)} written to {out}")
    return made
