"""Regression metrics with cluster (PDB-entry or sequence-cluster) bootstrap confidence intervals, built to work
on millions of functional groups.

Functional groups are nested in chains and chains in PDB entries, so rows are NOT independent: every CI here
resamples whole groups (PDB entries by default) with replacement.  All metrics are computed from per-group
sufficient statistics, so a bootstrap replicate costs O(number of groups), not O(number of rows):
  * Pearson r, MAE, RMSE, bias, R^2 -- exact;
  * Spearman rho -- point estimate exact; CI = Pearson correlation of the (fixed) ranks under the same group
    resampling (standard large-sample approximation; the ranks are not recomputed per replicate).

Definitions (x = predicted, y = actual): R2 = 1 - SSE / SST(y), MAE = mean|x - y|, RMSE, bias = mean(x - y).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

K = 9   # n, sx, sy, sxx, syy, sxy, sae, sse, se


def _clean(x, y, g):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    g = np.asarray(g)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok], g[ok]


def suff(x, y, g):
    codes, uniq = pd.factorize(pd.Series(g).astype(str), sort=True)
    G = len(uniq)
    M = np.zeros((G, K))
    d = x - y
    for k, v in enumerate((None, x, y, x * x, y * y, x * y, np.abs(d), d * d, d)):
        M[:, k] = np.bincount(codes, weights=v, minlength=G)
    return M, codes, np.asarray(uniq)


def from_suff(S):
    n, sx, sy, sxx, syy, sxy, sae, sse, se = (S[..., k] for k in range(K))
    with np.errstate(invalid="ignore", divide="ignore"):
        vx, vy = sxx - sx * sx / n, syy - sy * sy / n
        cov = sxy - sx * sy / n
        r = cov / np.sqrt(vx * vy)
        # a (numerically) constant predictor or target has no correlation (avoid 0/0 round-off giving +-inf)
        r = np.where((vx > 1e-9 * np.abs(sxx)) & (vy > 1e-9 * np.abs(syy)), r, np.nan)
        return dict(pearson_r=r, MAE=sae / n, RMSE=np.sqrt(np.maximum(sse, 0) / n), bias=se / n, R2=1 - sse / vy)


def boot_weights(G, n_boot, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(np.float64)


def score(x, y, groups, n_boot=1000, n_boot_spearman=None, seed=0):
    """n_boot_spearman is accepted for backward compatibility (Spearman CIs use the rank method above)."""
    x, y, g = _clean(x, y, groups)
    out = dict(n=int(len(x)), n_groups=int(pd.Series(g).nunique()))
    if len(x) < 3:
        return out
    M, codes, _ = suff(x, y, g)
    pt = from_suff(M.sum(0))
    out.update({k: float(v) for k, v in pt.items()})
    rx, ry = rankdata(x), rankdata(y)
    Mr, _, _ = suff(rx, ry, g)
    out["spearman_rho"] = float(from_suff(Mr.sum(0))["pearson_r"])
    G = len(M)
    if n_boot and G > 1:
        W = boot_weights(G, n_boot, seed)
        bs = from_suff(W @ M)
        bsr = from_suff(W @ Mr)["pearson_r"]
        for k, arr in list(bs.items()) + [("spearman_rho", bsr)]:
            v = arr[np.isfinite(arr)]
            if len(v):
                out[f"{k}_lo"], out[f"{k}_hi"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    return out


def paired_delta(xa, xb, y, groups, n_boot=1000, seed=0):
    """Method A minus method B on the same rows, same bootstrap draws.
    delta_pearson_r > 0 and delta_MAE < 0 mean A is better.  p_* = two-sided bootstrap p-value of 'no difference'."""
    xa, xb, y = (np.asarray(v, np.float64) for v in (xa, xb, y))
    g = np.asarray(groups)
    ok = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(y)
    xa, xb, y, g = xa[ok], xb[ok], y[ok], g[ok]
    out = dict(n=int(len(y)), n_groups=int(pd.Series(g).nunique()))
    if len(y) < 3:
        return out
    Ma, _, _ = suff(xa, y, g)
    Mb, _, _ = suff(xb, y, g)
    pa, pb = from_suff(Ma.sum(0)), from_suff(Mb.sum(0))
    for k in ("pearson_r", "MAE", "RMSE"):
        out[f"delta_{k}"] = float(pa[k] - pb[k])
    if n_boot and len(Ma) > 1:
        W = boot_weights(len(Ma), n_boot, seed)
        ba, bb = from_suff(W @ Ma), from_suff(W @ Mb)
        for k in ("pearson_r", "MAE", "RMSE"):
            d = ba[k] - bb[k]
            d = d[np.isfinite(d)]
            if len(d):
                out[f"delta_{k}_lo"], out[f"delta_{k}_hi"] = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
                out[f"p_{k}"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return out


def table(df, methods, target="rhpy_actual", by=None, group_col="pdb_id", n_boot=1000, n_boot_spearman=None,
          seed=0, min_rows=10):
    """Long table: one row per (method, stratum)."""
    rows = []
    strata = [("all", df)] if by is None else list(df.groupby(by, observed=True, sort=True))
    for key, d in strata:
        if len(d) < min_rows:
            continue
        for label, col in methods.items():
            if col not in d:
                continue
            s = score(d[col], d[target], d[group_col], n_boot, None, seed)
            fin = np.isfinite(d[col].to_numpy(np.float64))
            r = dict(method=label, column=col,
                     n_chains=int(pd.Series(d["chain_uid"].to_numpy()[fin]).nunique()) if "chain_uid" in d else None,
                     **s)
            if by is not None:
                if isinstance(by, (list, tuple)):
                    r.update(dict(zip(by, key if isinstance(key, tuple) else (key,))))
                else:
                    r[by] = key
            rows.append(r)
    return pd.DataFrame(rows)


def jackknife_by_group(x, y, groups):
    """Leave-one-group-out Pearson / MAE / bias for every group (vectorised with sufficient statistics)."""
    x, y, g = _clean(x, y, groups)
    M, codes, uniq = suff(x, y, g)
    T = M.sum(0)
    js = from_suff(T[None, :] - M)
    return pd.DataFrame(dict(left_out=uniq, n_left_out=M[:, 0].astype(int), pearson_r=js["pearson_r"],
                             MAE=js["MAE"], bias=js["bias"]))


def fmt_ci(row, k, nd=3):
    v = row.get(k)
    lo, hi = row.get(f"{k}_lo"), row.get(f"{k}_hi")
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if lo is None or (isinstance(lo, float) and not np.isfinite(lo)):
        return f"{v:.{nd}f}"
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
