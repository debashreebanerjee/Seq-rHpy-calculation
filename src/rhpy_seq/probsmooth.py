"""Probabilistic smoothing of the annular strip -- S2 part (fit, validate, select, freeze).

Data (all S2; nothing from S4 is read):
  * TRAINING + calibration: the S2 CALIBRATION-fold atom samples cached on Drive by train_pass
    (esm_features/train_samples/calib_*.npz: 660 ESM features of the residue pair, atom identities,
    true distance).  The FROZEN contact models are applied to them on CPU -> exactly the
    quantities stored for every S4 pair.  Contact models never saw these chains during tree
    fitting, so their outputs here behave like their outputs on S4.  No ESM recomputation.
  * VALIDATION: the S2 validation chain files written by validation_pass (same frozen models).
  * Intra-residue pairs: bin counts per residue-type atom pair from S2 FIT structures.

Methods for E[w(D) | 4.55 < D <= 4.75, x]:
  A  constant: S2 FIT mean of w over strip pairs (already in the frozen contact bundle)
  B  LightGBM regression of w(d) (cross-entropy objective) + isotonic recalibration
  D  LightGBM 4-class model of the strip bin + temperature scaling; E = sum_k q_k * wbar_k
     with EXACT bin-integrated weights wbar_k
Selection: simplest of A -> B -> D whose PDB-grouped paired-bootstrap difference in the primary
metric (per-atom summed rHpy1 contribution MAE, hard lists) to the best includes 0.
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import metrics as M
from .atomfeat import d2_features
from .config import P
from .io_utils import atomic_to_csv, atomic_write_json, read_json, safe_name, sha256_file, signature_of
from .models import assign_regions, combine_hierarchical, fit_multiclass, fit_regressor
from .probsmooth_apply import (CATEGORICAL, FEATURE_NAMES, PS_VERSION, StripBinModel, StripWeightRegressor,
                               bin_edges, bin_integrated_weights, bin_of_strip_weight, intra_lookup, post_features,
                               ps_bundle_path)
from .switching import switching_weight, transition_bin_of_distance

SEP_STRATA = ((1, 1), (2, 2), (3, 4), (5, 12), (13, 24), (25, 10 ** 9))


def _sep_label(sep):
    sep = np.abs(np.asarray(sep))
    out = np.full(len(sep), "", dtype="U8")
    for lo, hi in SEP_STRATA:
        out[(sep >= lo) & (sep <= hi)] = f"{lo}-{hi}" if hi < 10 ** 9 else f">={lo}"
    return out


def ps_config_signature(cfg):
    keys = [k for k in sorted(cfg) if k.startswith("PS_") and k not in ("PS_MAX_SHARDS_PER_RUN", "PS_EXPORT_CSV",
                                                                         "PS_FILE_C_SCOPE")]
    return signature_of({k: cfg[k] for k in keys} | {"switch": cfg["SWITCH_FUNCTION"], "store": cfg["STORE_MIN_PROB"],
                                                     "seed": cfg["SEED"], "version": PS_VERSION})


def _frozen_contact(cfg):
    from .predict import load_bundle
    final = P(cfg, "models", "final")
    B = load_bundle(final / "frozen_bundle.joblib")
    sel = read_json(final / "frozen_selection.json")
    return B, sel


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def calibration_strip_rows(cfg, B, log):
    """True strip atom pairs of the S2 calibration-fold samples, with the frozen models' outputs."""
    from .predict import _expected_weight
    sd = P(cfg, "esm_features", "train_samples")
    th = B["thresholds"]
    tau = float(th["candidate_tau"])
    am = B["atom_model"]
    keep = {k: [] for k in ("ra_i", "ra_j", "sep", "p_in", "p_tr", "c25", "c45", "ew", "w", "d", "wn", "pdb", "chain",
                            "stored")}
    n_chains = n_strip_all = 0
    for f in sorted(sd.glob("calib_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            if "AK_resX" not in z.files:
                continue
            X = z["AK_resX"].astype(np.float32)
            res_sep, res_pi, row = z["AK_res_sep"], z["AK_res_pi"], z["AK_res_row"]
            ra_i, ra_j, cls, d, w, pi_a = (z[f"AK_{k}"] for k in ("ra_i", "ra_j", "cls", "d", "w", "pi_atom"))
            pdb, uid = str(z["pdb_id"]), str(z["chain_uid"])
        n_chains += 1
        m = cls == 2
        n_strip_all += int(m.sum())
        if not m.any():
            continue
        row, ra_i, ra_j, d, w, pi_a = row[m], ra_i[m], ra_j[m], d[m], w[m], pi_a[m]
        c25, c45 = B["residue_model"].calibrated(X)
        pcs = B["pca"].transform(X)
        sep = res_sep[row].astype(np.int64)
        rc25, rc45 = np.asarray(c25, np.float64)[row], np.asarray(c45, np.float64)[row]
        if am is None:
            p_in, p_tr = rc25, np.clip(rc45 - rc25, 0, 1)
        else:
            F = am.features(ra_i, ra_j, sep, esm_rows=X[row] if am.layout == "D792" else None,
                            pcs_rows=pcs[row] if am.layout == "D2" else None)
            q25, q45 = am.conditional(F)
            p_in, p_tr, _ = combine_hierarchical(rc45, q25, q45)
        F2 = d2_features(ra_i, ra_j, sep, pcs[row]) if B["smoothing_method"] != "A" else None
        ew = _expected_weight(B, p_in, p_tr, rc45, F2)
        cand = rc45 >= tau
        p_in, p_tr, ew = np.where(cand, p_in, 0), np.where(cand, p_tr, 0), np.where(cand, ew, 0)
        stored = cand & ((p_in + p_tr) >= cfg["STORE_MIN_PROB"])
        for k, v in (("ra_i", ra_i), ("ra_j", ra_j), ("sep", sep), ("p_in", p_in), ("p_tr", p_tr), ("c25", rc25),
                     ("c45", rc45), ("ew", ew), ("w", w.astype(np.float64)), ("d", d.astype(np.float64)),
                     ("wn", 1.0 / (res_pi[row].astype(np.float64) * pi_a.astype(np.float64))),
                     ("pdb", np.full(len(w), pdb, dtype=object)), ("chain", np.full(len(w), uid, dtype=object)),
                     ("stored", stored)):
            keep[k].append(v)
    if not keep["w"]:
        raise RuntimeError("no true strip pairs in the S2 calibration-fold samples (esm_features/train_samples)")
    R = {k: np.concatenate(v) for k, v in keep.items()}
    R["bin"] = bin_of_strip_weight(R["w"], cfg["PS_N_BINS"], cfg["SWITCH_FUNCTION"])
    log(f"calibration fold: {n_chains} chains, {n_strip_all} true strip pairs, {int(R['stored'].sum())} of them "
        f"stored by the frozen contact model (these are used)")
    return R


def validation_chains(cfg):
    from .selection import _load_chain
    man = pd.read_csv(P(cfg, "validation_results", "validation_pass_manifest.csv"))
    ok = man[man.status.isin(["ok", "reused"])]
    out = []
    for f in ok.file:
        ch = _load_chain(f)
        if "a_U" in ch:
            out.append(ch)
    return out, man


def validation_rows(cfg, B, sel, ch):
    """All stored atom rows of one validation chain + truth (inter-residue)."""
    from .selection import _atom_rows
    R, D, S = sel["residue_model"], sel["atom_model"], sel["smoothing_method"]
    th = B["thresholds"]
    tau = float(th["candidate_tau"])
    r = _atom_rows(ch, R, D, tau, B["smoothing"], calibrated=True)
    obs = ch["a_obs"]
    U, aU = ch["U_idx"], ch["a_U"]
    c25 = ch[f"res_{R}_c25"].astype(np.float64)[U][aU][obs]
    c45 = ch[f"res_{R}_c45"].astype(np.float64)[U][aU][obs]
    sep = ch["res_sep"].astype(np.int64)[U][aU][obs]
    p_in, p_tr = r["p_in"], r["p_tr"]
    stored = r["cand"] & ((p_in + p_tr) >= cfg["STORE_MIN_PROB"])
    region = assign_regions(p_in, p_tr, th["atom_inner"], th["atom_transition"])
    region[~stored] = 0
    return dict(ra_i=ch["a_ra_i"][obs], ra_j=ch["a_ra_j"][obs], sep=sep, p_in=p_in, p_tr=p_tr, c25=c25, c45=c45,
                ew=r["ew"][S], stored=stored, region=region, cls=r["cls"], w=r["w"], ai=r["ai"], aj=r["aj"],
                b_esm=np.clip(ch["sm_B_what"].astype(np.float64)[obs], 0, 1))


def intra_type_table(cfg, log, alpha=2.0):
    """Strip-bin counts per intra-residue residue-type atom pair from S2 FIT structures (the FIT
    chain list is read from the cached fit_*.npz sample files: the split the models were trained on)."""
    from .io_utils import load_npz_checked
    from .pipeline import label_path
    from .sampling import label_atom_index
    sd = P(cfg, "esm_features", "train_samples")
    K = cfg["PS_N_BINS"]
    acc = {}
    n_chain = 0
    for f in sorted(sd.glob("fit_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            uid = str(z["chain_uid"])
        lab = load_npz_checked(label_path(cfg, "S2", uid))
        if lab is None or "intra_d" not in lab:
            continue
        n_chain += 1
        _, _, ra = label_atom_index(lab)
        d = lab["intra_d"].astype(np.float64)
        m = (d > 4.55) & (d <= 4.75)
        if not m.any():
            continue
        a, b = lab["intra_i"][m].astype(np.int64), lab["intra_j"][m].astype(np.int64)
        bins = transition_bin_of_distance(d[m], K)
        w = switching_weight(d[m], kind=cfg["SWITCH_FUNCTION"])
        for x, y, k, ww in zip(np.minimum(ra[a], ra[b]), np.maximum(ra[a], ra[b]), bins, w):
            s = acc.setdefault((int(x), int(y)), [np.zeros(K), 0.0])
            s[0][int(k)] += 1
            s[1] += ww
    if not acc:
        marg = np.full(K, 1.0 / K)
        return pd.DataFrame(columns=["ra_lo", "ra_hi", "n_strip"] + [f"q{k + 1}" for k in range(K)] + ["w_cond_mean"]), marg, 0.5
    tot = np.sum([v[0] for v in acc.values()], axis=0)
    marg = tot / tot.sum()
    wsum = np.sum([v[1] for v in acc.values()])
    wmean_all = float(wsum / tot.sum())
    rows = []
    for (x, y), (cnt, ws) in sorted(acc.items()):
        n = cnt.sum()
        q = (cnt + alpha * marg) / (n + alpha)
        rows.append(dict(ra_lo=x, ra_hi=y, n_strip=int(n), **{f"q{k + 1}": float(q[k]) for k in range(K)},
                         w_cond_mean=float((ws + alpha * wmean_all) / (n + alpha))))
    log(f"intra-residue strip table: {len(rows)} residue-type atom pairs from {n_chain} S2 FIT chains")
    return pd.DataFrame(rows), marg, wmean_all


# ----------------------------------------------------------------------------
# Fitting (calibration fold only)
# ----------------------------------------------------------------------------

def _inner_split(groups, fractions, seed):
    """PDB-grouped fit / early-stopping / calibration assignment inside the calibration fold."""
    u = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    if len(u) >= 3:
        perm = u[rng.permutation(len(u))]
        n1 = max(1, int(round(fractions[0] * len(u))))
        n2 = max(1, int(round(fractions[1] * len(u))))
        n1 = min(n1, len(u) - 2)
        role = {g: (0 if i < n1 else 1 if i < n1 + n2 else 2) for i, g in enumerate(perm)}
        return np.array([role[g] for g in groups], dtype=np.int8), False
    r = rng.random(len(groups))                  # tiny smoke data: row-level fallback (flagged)
    return np.where(r < fractions[0], 0, np.where(r < fractions[0] + fractions[1], 1, 2)).astype(np.int8), True


def _fit_temperature(model, F, y, w):
    from scipy.optimize import minimize_scalar
    if len(y) < 10:
        return 1.0
    Z = model.raw_logits(F)
    cls = model.classes
    col = np.array([cls.index(int(k)) if int(k) in cls else -1 for k in y])
    ok = col >= 0

    def nll(logT):
        z = Z[ok] / np.exp(logT)
        z = z - z.max(axis=1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -float(np.average(lp[np.arange(ok.sum()), col[ok]], weights=w[ok]))
    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def fit_methods(cfg, Rcal, log):
    K = cfg["PS_N_BINS"]
    use = Rcal["stored"]
    F = post_features(Rcal["ra_i"][use], Rcal["ra_j"][use], Rcal["sep"][use], Rcal["p_in"][use], Rcal["p_tr"][use],
                      Rcal["c25"][use], Rcal["c45"][use], Rcal["ew"][use])
    y, w, wn, g = Rcal["bin"][use], Rcal["w"][use], Rcal["wn"][use], Rcal["pdb"][use]
    role, fallback = _inner_split(g, cfg["PS_INNER_SPLIT"], cfg["SEED"] + 101)
    fit, es, cal = role == 0, role == 1, role == 2
    seed, nj, esr = cfg["SEED"], cfg["N_JOBS"], cfg["EARLY_STOPPING_ROUNDS"]
    times = {}
    t0 = time.time()
    present = np.unique(y[fit])
    okes = es & np.isin(y, present)
    mD = fit_multiclass(F[fit], y[fit].astype(int), wn[fit], cfg["PS_LGBM"], seed, nj,
                        F[okes] if okes.sum() > 5 else None, y[okes].astype(int) if okes.sum() > 5 else None,
                        wn[okes] if okes.sum() > 5 else None, esr, categorical=CATEGORICAL)
    marg = np.bincount(y[fit], weights=wn[fit], minlength=K) / wn[fit].sum()
    D = StripBinModel(mD, K, 1.0, marginal=marg)
    D.temperature = _fit_temperature(D, F[cal], y[cal], wn[cal])
    times["D_fit_seconds"] = time.time() - t0
    t0 = time.time()
    mB = fit_regressor(F[fit], w[fit], wn[fit], cfg["PS_LGBM"], seed, nj, objective="cross_entropy",
                       Xv=F[es] if es.sum() > 5 else None, yv=w[es] if es.sum() > 5 else None,
                       wv=wn[es] if es.sum() > 5 else None, es_rounds=esr, categorical=CATEGORICAL)
    Bm = StripWeightRegressor(mB)
    if cal.sum() >= 20:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.clip(mB.predict(F[cal]), 0, 1), w[cal], sample_weight=wn[cal])
        Bm.iso = iso
    times["B_fit_seconds"] = time.time() - t0
    info = dict(n_rows_fit=int(fit.sum()), n_rows_early_stopping=int(es.sum()), n_rows_calibration=int(cal.sum()),
                n_pdb_fit=int(len(set(g[fit]))), n_pdb_es=int(len(set(g[es]))), n_pdb_cal=int(len(set(g[cal]))),
                inner_split_row_level_fallback=bool(fallback), temperature_D=float(D.temperature),
                trees_D=int(getattr(mD, "best_iteration_", 0) or mD.n_estimators),
                trees_B=int(getattr(mB, "best_iteration_", 0) or mB.n_estimators),
                strip_bin_marginal_calibration_fold=list(map(float, marg)), **times)
    log(f"Method D: temperature {D.temperature:.3f}; Method B fitted; rows fit/es/cal = "
        f"{info['n_rows_fit']}/{info['n_rows_early_stopping']}/{info['n_rows_calibration']}")
    return D, Bm, info


# ----------------------------------------------------------------------------
# Validation (S2 validation chains only)
# ----------------------------------------------------------------------------

def _reliability(pred, true, n_bins=10):
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = b == k
        if m.any():
            rows.append(dict(bin_lo=edges[k], bin_hi=edges[k + 1], n=int(m.sum()), mean_pred=float(pred[m].mean()),
                             mean_true=float(true[m].mean())))
    df = pd.DataFrame(rows)
    ece = float((df.n * (df.mean_pred - df.mean_true).abs()).sum() / max(df.n.sum(), 1)) if len(df) else np.nan
    if len(pred) > 2 and np.std(pred) > 1e-9:
        import warnings
        with warnings.catch_warnings():          # near-constant predictions make the fit ill-conditioned
            warnings.simplefilter("ignore")
            slope, intercept = np.polyfit(pred, true, 1)
    else:
        slope = intercept = np.nan
    return df, ece, float(slope), float(intercept)


def evaluate_validation(cfg, B, sel, PS, chains, log):
    """Every metric of the comparison; returns dict of DataFrames + per-PDB bootstrap stats."""
    K = PS["n_bins"]
    wk = np.asarray(PS["bin_weights_analytic"])
    methods = ["A", "B", "D"]
    refs = ["hard_4p55", "hard_4p75", "midpoint_0p5", "B_esm_reference", "oracle_true_strip_weight"]
    schemes = methods + refs
    per_pdb = {s: {} for s in schemes}            # hard per-atom sums: [abs, sq, signed, n]
    per_pdb_soft = {s: {} for s in methods}
    per_pdb_strip = {s: {} for s in methods + ["midpoint_0p5", "B_esm_reference"]}   # [abs, sq, n]
    strip_rows = {k: [] for k in ("A", "B", "D", "mid", "besm", "w", "bin", "q", "sep", "pdb")}
    comp = np.zeros((3, 3))                       # predicted region (rows 0..2) x true class (cols)
    n_true_strip = n_true_strip_stored = 0
    t_pred = {"B": 0.0, "D": 0.0}
    n_pred_rows = 0
    for ch in chains:
        v = validation_rows(cfg, B, sel, ch)
        g = str(ch["pdb_id"])
        st = v["stored"]
        n_true_strip += int((v["cls"] == 2).sum())
        n_true_strip_stored += int(((v["cls"] == 2) & st).sum())
        idx = np.flatnonzero(st)
        F = post_features(v["ra_i"][idx], v["ra_j"][idx], v["sep"][idx], v["p_in"][idx], v["p_tr"][idx],
                          v["c25"][idx], v["c45"][idx], v["ew"][idx])
        n = len(v["cls"])
        E = {m: np.zeros(n) for m in methods}
        t0 = time.time()
        q = np.zeros((n, K))
        q[idx] = PS["D"].predict_q(F)
        t_pred["D"] += time.time() - t0
        t0 = time.time()
        E["B"][idx] = PS["B"].predict(F)
        t_pred["B"] += time.time() - t0
        n_pred_rows += len(idx)
        E["A"][:] = PS["wbar_A"]
        E["D"] = np.clip(q @ wk, 0, 1)
        reg, cls, wt = v["region"], v["cls"], v["w"]
        for a in range(3):
            for c in range(3):
                comp[a, c] += int(((reg == a) & (cls == c)).sum())
        truth = ch["atom_true_wsum"].astype(np.float64)
        okat = np.isfinite(truth)
        nat = len(truth)

        def atom_err(contrib):
            s = np.zeros(nat)
            np.add.at(s, v["ai"], contrib)
            np.add.at(s, v["aj"], contrib)
            e = s[okat] - truth[okat]
            return np.array([np.abs(e).sum(), (e ** 2).sum(), e.sum(), okat.sum()])
        strip_w = dict(E)
        strip_w.update(hard_4p55=np.zeros(n), hard_4p75=np.ones(n), midpoint_0p5=np.full(n, 0.5),
                       B_esm_reference=v["b_esm"], oracle_true_strip_weight=wt)
        for s in schemes:
            hard = np.where(reg == 1, 1.0, np.where(reg == 2, strip_w[s], 0.0))
            cur = atom_err(hard)
            per_pdb[s][g] = per_pdb[s].get(g, 0) + cur
        for m in methods:
            soft = np.where(st, v["p_in"] + v["p_tr"] * E[m], 0.0)
            per_pdb_soft[m][g] = per_pdb_soft[m].get(g, 0) + atom_err(soft)
        ts = (cls == 2) & st
        if ts.any():
            for s, key in (("A", "A"), ("B", "B"), ("D", "D"), ("midpoint_0p5", "mid"), ("B_esm_reference", "besm")):
                e = strip_w[s][ts] - wt[ts]
                per_pdb_strip[s][g] = per_pdb_strip[s].get(g, 0) + np.array([np.abs(e).sum(), (e ** 2).sum(), ts.sum()])
                strip_rows[key].append(strip_w[s][ts])
            strip_rows["w"].append(wt[ts])
            strip_rows["bin"].append(bin_of_strip_weight(wt[ts], K, cfg["SWITCH_FUNCTION"]))
            strip_rows["q"].append(q[ts])
            strip_rows["sep"].append(v["sep"][ts])
            strip_rows["pdb"].append(np.full(int(ts.sum()), g, dtype=object))
    SR = {k: (np.concatenate(v) if v else np.empty(0)) for k, v in strip_rows.items()}
    if len(SR["q"]) == 0:
        SR["q"] = np.zeros((0, K))
    groups = sorted(set().union(*[set(d) for d in per_pdb.values()]))
    nb, seed = cfg["N_BOOTSTRAP"], cfg["SEED"]

    def boot(st, fn):
        gg = [x for x in groups if x in st]
        return M.grouped_bootstrap(gg, {x: [st[x]] for x in gg}, lambda z: fn(z[0]), nb, seed) if gg else []
    mae = lambda z: z[0] / max(z[3], 1)                     # noqa: E731
    rmse = lambda z: float(np.sqrt(z[1] / max(z[3], 1)))    # noqa: E731
    smae = lambda z: z[0] / max(z[2], 1)                    # noqa: E731
    rows = []
    for s in schemes:
        tot = np.sum(list(per_pdb[s].values()), axis=0) if per_pdb[s] else np.zeros(4)
        r = dict(scheme=s, deployable=s in methods,
                 atom_sum_mae=mae(tot), atom_sum_mae_ci95=M.ci(boot(per_pdb[s], mae)), atom_sum_rmse=rmse(tot),
                 atom_sum_bias=tot[2] / max(tot[3], 1), n_atoms=int(tot[3]))
        if s in per_pdb_strip:
            ts_ = np.sum(list(per_pdb_strip[s].values()), axis=0) if per_pdb_strip[s] else np.zeros(3)
            r.update(strip_weight_mae=smae(ts_), strip_weight_mae_ci95=M.ci(boot(per_pdb_strip[s], smae)),
                     strip_weight_rmse=float(np.sqrt(ts_[1] / max(ts_[2], 1))), n_true_strip_pairs=int(ts_[2]))
        if s in per_pdb_soft:
            so = np.sum(list(per_pdb_soft[s].values()), axis=0)
            r.update(soft_atom_sum_mae=mae(so), soft_atom_sum_bias=so[2] / max(so[3], 1))
        rows.append(r)
    comp_df = pd.DataFrame(rows)
    # calibration
    cal_rows, rel_tables = [], []
    for m, key in (("A", "A"), ("B", "B"), ("D", "D"), ("B_esm_reference", "besm")):
        if len(SR["w"]) == 0:
            break
        df, ece, slope, icpt = _reliability(SR[key], SR["w"])
        rel_tables.append(df.assign(method=m))
        cal_rows.append(dict(method=m, ece_strip_weight=ece, calibration_slope=slope, calibration_intercept=icpt,
                             mean_pred=float(np.mean(SR[key])), mean_true=float(np.mean(SR["w"]))))
    bin_rel, bin_summary = [], {}
    if len(SR["w"]):
        Y = np.eye(K)[SR["bin"].astype(int)]
        Q = SR["q"]
        bin_summary = dict(multiclass_brier=float(((Q - Y) ** 2).sum(axis=1).mean()),
                           log_loss=float(-np.mean(np.log(np.clip(Q[np.arange(len(Q)), SR["bin"].astype(int)], 1e-12, 1)))),
                           top_label_accuracy=float((Q.argmax(1) == SR["bin"]).mean()),
                           marginal_log_loss=float(-np.mean(np.log(np.clip(
                               np.asarray(PS["D"].marginal)[SR["bin"].astype(int)], 1e-12, 1)))),
                           observed_bin_frequencies=list(map(float, Y.mean(0))),
                           mean_predicted_q=list(map(float, Q.mean(0))))
        for k in range(K):
            df, ece, _, _ = _reliability(Q[:, k], Y[:, k])
            bin_rel.append(df.assign(bin=k + 1, ece=ece))
    # per protein, by separation
    pp = []
    for s in methods + ["midpoint_0p5"]:
        for g, st in per_pdb[s].items():
            r = dict(pdb_id=g, scheme=s, atom_sum_mae=mae(st), n_atoms=int(st[3]))
            if g in per_pdb_strip.get(s, {}):
                r.update(strip_weight_mae=smae(per_pdb_strip[s][g]), n_true_strip_pairs=int(per_pdb_strip[s][g][2]))
            pp.append(r)
    sep_rows = []
    if len(SR["w"]):
        lab = _sep_label(SR["sep"])
        for stratum in [x for x in dict.fromkeys(_sep_label(np.array([1, 2, 3, 5, 13, 25])))]:
            m = lab == stratum
            if not m.any():
                continue
            r = dict(separation=stratum, n_true_strip_pairs=int(m.sum()), mean_true_w=float(SR["w"][m].mean()))
            for s, key in (("A", "A"), ("B", "B"), ("D", "D"), ("midpoint_0p5", "mid")):
                r[f"strip_mae_{s}"] = float(np.abs(SR[key][m] - SR["w"][m]).mean())
            sep_rows.append(r)
    comp_reg = pd.DataFrame(comp, index=["predicted_outside_or_unstored", "predicted_inner", "predicted_strip"],
                            columns=["true_outside", "true_inner", "true_strip"]).reset_index(names="predicted")
    runtime = pd.DataFrame([dict(method=m, fit_seconds=PS["fit_info"].get(f"{m}_fit_seconds", 0.0),
                                 predict_seconds_per_100k_pairs=(t_pred.get(m, 0.0) / max(n_pred_rows, 1) * 1e5),
                                 parameters=("1 number" if m == "A" else f"{PS['fit_info'].get('trees_' + m)} trees" +
                                             (" x 4 classes + temperature" if m == "D" else " + isotonic")))
                            for m in methods])
    extra = dict(n_validation_chains=len(chains), n_validation_pdbs=len(groups), n_true_strip_pairs=n_true_strip,
                 n_true_strip_pairs_stored=n_true_strip_stored, D_bin_summary=bin_summary)
    out = dict(comparison=comp_df, calibration=pd.DataFrame(cal_rows),
               reliability=pd.concat(rel_tables, ignore_index=True) if rel_tables else pd.DataFrame(),
               bin_reliability=pd.concat(bin_rel, ignore_index=True) if bin_rel else pd.DataFrame(),
               per_protein=pd.DataFrame(pp), by_separation=pd.DataFrame(sep_rows), region_composition=comp_reg,
               runtime=runtime)
    return out, SR, per_pdb, groups, extra


def intra_validation(cfg, PS, chains):
    K = PS["n_bins"]
    wk = np.asarray(PS["bin_weights_analytic"])
    acc = {k: [] for k in ("w", "A", "B", "D")}
    for ch in chains:
        if "i_ra_i" not in ch:
            continue
        m = ch["i_cls"] == 2
        if not m.any():
            continue
        q, b, _ = intra_lookup(PS, ch["i_ra_i"][m], ch["i_ra_j"][m])
        acc["w"].append(ch["i_w"][m].astype(np.float64))
        acc["A"].append(np.full(int(m.sum()), PS["wbar_A"]))
        acc["B"].append(b)
        acc["D"].append(q @ wk)
    if not acc["w"]:
        return pd.DataFrame()
    w = np.concatenate(acc["w"])
    return pd.DataFrame([dict(method=m, n_true_strip_intra_pairs=len(w),
                              strip_weight_mae=float(np.abs(np.concatenate(acc[m]) - w).mean()),
                              strip_weight_rmse=float(np.sqrt(((np.concatenate(acc[m]) - w) ** 2).mean())))
                         for m in ("A", "B", "D")])


def resolution_floor(cfg, Rcal):
    """How much error the bin approximation itself costs, with the TRUE bin known (oracle q):
    mean |w(d) - wbar_bin(d)| over S2 calibration-fold strip pairs, for several bin counts."""
    d, wn = Rcal["d"], Rcal["wn"]
    w = switching_weight(d, kind=cfg["SWITCH_FUNCTION"])
    rows = []
    for K in cfg["PS_RESOLUTION_BINS"]:
        wk = bin_integrated_weights(K, cfg["SWITCH_FUNCTION"])
        b = transition_bin_of_distance(d, K)
        ok = b >= 0
        err = np.abs(w[ok] - wk[b[ok]])
        emp = [float(np.average(w[ok][b[ok] == k], weights=wn[ok][b[ok] == k])) if (b[ok] == k).any() else np.nan
               for k in range(K)]
        rows.append(dict(n_bins=K, oracle_bin_mae=float(np.average(err, weights=wn[ok])),
                         max_abs_analytic_minus_empirical_bin_mean=float(np.nanmax(np.abs(np.array(emp) - wk))),
                         n_pairs=int(ok.sum())))
    rows.append(dict(n_bins="none (Method A constant)", oracle_bin_mae=float(np.average(
        np.abs(w - np.average(w, weights=wn)), weights=wn)), n_pairs=int(len(w))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Leakage checks
# ----------------------------------------------------------------------------

def leakage_checks(cfg, Rcal, chains, s4=None):
    cal_pdb = set(Rcal["pdb"])
    val_pdb = {str(c["pdb_id"]) for c in chains}
    fit_pdb = set()
    for f in P(cfg, "esm_features", "train_samples").glob("fit_*.npz"):
        with np.load(f, allow_pickle=False) as z:
            fit_pdb.add(str(z["pdb_id"]))
    res = dict(calibration_vs_validation_pdb_overlap=sorted(cal_pdb & val_pdb),
               fit_vs_validation_pdb_overlap=sorted(fit_pdb & val_pdb))
    if s4 is not None:
        s4p = set(s4.pdb_id.dropna())
        res["s2_used_vs_s4_pdb_overlap"] = sorted((cal_pdb | val_pdb | fit_pdb) & s4p)
    bad = {k: v for k, v in res.items() if v}
    if bad:
        raise RuntimeError(f"LEAKAGE: PDB overlap between data roles: {bad}")
    res["checked"] = True
    return res


# ----------------------------------------------------------------------------
# Main stage
# ----------------------------------------------------------------------------

def freeze_probabilistic_smoothing(cfg, log, s4=None):
    """Fit A/B/D on the S2 calibration fold, compare on S2 validation, select, freeze.  Reused when the
    contact bundle, the data files and the PS_* settings are unchanged (no retraining on resume)."""
    B, sel = _frozen_contact(cfg)
    vdir = P(cfg, "validation_results", "probabilistic_smoothing")
    vdir.mkdir(parents=True, exist_ok=True)
    chains, man = validation_chains(cfg)
    calib_files = sorted(p.name for p in P(cfg, "esm_features", "train_samples").glob("calib_*.npz"))
    data_sig = signature_of({"calib": calib_files, "val": sorted(man.chain_uid.astype(str))})
    sig = signature_of({"contact": B["sha256"], "cfg": ps_config_signature(cfg), "data": data_sig})
    jpath = P(cfg, "models", "final", "probabilistic_smoothing.json")
    prev = read_json(jpath, {}) or {}
    if prev.get("signature") == sig and ps_bundle_path(cfg).exists() and not cfg.get("PS_OVERWRITE"):
        log(f"probabilistic smoothing already frozen (method {prev['selected_method']}): REUSED")
        return prev
    t_all = time.time()
    Rcal = calibration_strip_rows(cfg, B, log)
    leak = leakage_checks(cfg, Rcal, chains, s4)
    K = cfg["PS_N_BINS"]
    wk = bin_integrated_weights(K, cfg["SWITCH_FUNCTION"])
    D, Bm, info = fit_methods(cfg, Rcal, log)
    tab, marg_intra, wmean_intra = intra_type_table(cfg, log, cfg["PS_DIRICHLET_ALPHA"])
    st = Rcal["stored"]
    emp = [float(np.average(Rcal["w"][st & (Rcal["bin"] == k)], weights=Rcal["wn"][st & (Rcal["bin"] == k)]))
           if (st & (Rcal["bin"] == k)).any() else np.nan for k in range(K)]
    PS = dict(version=PS_VERSION, n_bins=K, bin_edges=list(map(float, bin_edges(K))), switch_kind=cfg["SWITCH_FUNCTION"],
              bin_weights_analytic=list(map(float, wk)), bin_weights_empirical_s2_calibration=emp,
              wbar_A=float(B["smoothing"]["wbar"]), D=D, B=Bm, intra_table=tab,
              intra_marginal_q=np.asarray(marg_intra), intra_wbar=float(wmean_intra), feature_names=FEATURE_NAMES,
              categorical=CATEGORICAL, contact_bundle_sha256=B["sha256"],
              contact_models=dict(residue=sel["residue_model"], atom=sel["atom_model"], smoothing=sel["smoothing_method"],
                                  thresholds=B["thresholds"]),
              fit_info=info, selected_method=None, s4_used_for_any_decision=False)
    PS["fit_info"]["A_fit_seconds"] = 0.0
    res, SR, per_pdb, groups, extra = evaluate_validation(cfg, B, sel, PS, chains, log)
    # selection on S2 validation only
    order = list(cfg["PS_SIMPLICITY_ORDER"])
    nb, seed = cfg["N_BOOTSTRAP"], cfg["SEED"]
    mae = lambda z: z[0][0] / max(z[0][3], 1)   # noqa: E731
    point = {m: -float(res["comparison"].set_index("scheme").loc[m, "atom_sum_mae"]) for m in order}
    boots = {m: -np.asarray(M.grouped_bootstrap([g for g in groups if g in per_pdb[m]],
                                                {g: [per_pdb[m][g]] for g in per_pdb[m]}, mae, nb, seed))
             for m in order}
    from .selection import _pick_simplest
    chosen, best, evidence = _pick_simplest(boots, point, order, log, "probabilistic strip smoothing")
    PS["selected_method"] = chosen
    PS["selection"] = dict(primary_metric="per-atom summed rHpy1 contribution MAE (hard lists)", order=order,
                           chosen=chosen, best_point=best, evidence=evidence)
    intra_df = intra_validation(cfg, PS, chains)
    floor_df = resolution_floor(cfg, Rcal)
    for name, df in (("method_comparison.csv", res["comparison"]), ("strip_weight_calibration.csv", res["calibration"]),
                     ("strip_weight_reliability.csv", res["reliability"]), ("D_bin_reliability.csv", res["bin_reliability"]),
                     ("per_protein.csv", res["per_protein"]), ("by_separation.csv", res["by_separation"]),
                     ("predicted_region_composition.csv", res["region_composition"]), ("runtime.csv", res["runtime"]),
                     ("intra_residue.csv", intra_df), ("resolution_floor.csv", floor_df)):
        atomic_to_csv(df, vdir / name)
    # data for the figures (S2 only)
    np.savez_compressed(vdir / "figure_data_s2.npz", cal_d=Rcal["d"], cal_wn=Rcal["wn"], cal_stored=Rcal["stored"],
                        val_w=SR["w"], val_bin=SR["bin"], val_A=SR["A"], val_B=SR["B"], val_D=SR["D"], val_q=SR["q"],
                        val_sep=SR["sep"])
    bpath = ps_bundle_path(cfg)
    joblib.dump(PS, bpath)
    summary = dict(signature=sig, selected_method=chosen, selection=PS["selection"], smoothing_version=PS_VERSION,
                   bin_edges=PS["bin_edges"], bin_weights_analytic=PS["bin_weights_analytic"],
                   bin_weights_empirical_s2_calibration=emp, wbar_A=PS["wbar_A"], fit_info=info, leakage=leak,
                   validation=extra, contact_bundle_sha256=B["sha256"], smoothing_bundle_sha256=sha256_file(bpath),
                   s4_used_for_any_decision=False, seconds=round(time.time() - t_all, 1),
                   frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   data="fit: S2 calibration-fold samples; validation: S2 validation chains; intra table: S2 FIT")
    atomic_write_json(jpath, summary)
    log(f"probabilistic smoothing FROZEN (S2 only): selected Method {chosen}")
    return summary
