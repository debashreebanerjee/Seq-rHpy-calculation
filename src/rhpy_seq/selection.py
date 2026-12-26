"""S2-validation model comparison, selection and freezing.  S4 is never read here."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import metrics as M
from .config import P
from .io_utils import atomic_to_csv, atomic_write_json, read_json, sha256_file
from .models import assign_regions, combine_hierarchical
from .pipeline import (ATOM_MODELS, RES_MODELS, SIMPLICITY_ATOM, SIMPLICITY_RES, SIMPLICITY_SMOOTH,
                       load_candidates)
from .rhpy_interface import aggregate_group_environment, group_lookup, provisional_groups
from .switching import REGION_INNER, REGION_TRANSITION


def _load_chain(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _pick_simplest(scores_boot, point, order, log=print, label=""):
    """Simplest candidate whose paired-bootstrap score difference to the best has a
    95% interval that includes 0 (i.e. not significantly worse)."""
    best = max(point, key=point.get)
    chosen = best
    evidence = {}
    for name in order:
        if name not in point:
            continue
        diff = np.asarray(scores_boot[best]) - np.asarray(scores_boot[name])
        lo, hi = M.ci(diff)
        evidence[name] = dict(point=point[name], diff_to_best=point[best] - point[name], diff_ci95=[lo, hi])
        if name == best or lo <= 0:
            chosen = name
            break
    log(f"[{label}] best={best} ({point[best]:.4f}); chosen (simplest not significantly worse)={chosen}")
    return chosen, best, evidence


def residue_level(cfg, chains, log):
    rows, per_chain, strata = [], [], []
    stats = {}
    for m in RES_MODELS:
        for task, cl in (("le_4p55", lambda c: c == 1), ("le_4p75", lambda c: c >= 1)):
            for kind in ("cal", "raw"):
                key = ("c" if kind == "cal" else "raw") + ("25" if task == "le_4p55" else "45")
                ys, ss, seps, grp = [], [], [], []
                for ch in chains:
                    kn = ch["res_known"]
                    ys.append(cl(ch["res_cls"][kn]))
                    ss.append(ch[f"res_{m}_{key}"][kn].astype(np.float64))
                    seps.append(ch["res_sep"][kn])
                    grp.append(str(ch["pdb_id"]))
                y, s, sep = np.concatenate(ys), np.concatenate(ss), np.concatenate(seps)
                rep = M.binary_report(y, s, name=f"residue_{task}")
                rep.update(model=m, probabilities=kind)
                rows.append(rep)
                t = rep["threshold"]
                if kind == "cal":
                    st = M.separation_stratum(sep)
                    for lab in np.unique(st):
                        mk = st == lab
                        if mk.sum() and y[mk].any():
                            r2 = M.binary_report(y[mk], s[mk], threshold=t, name=f"residue_{task}")
                            strata.append(dict(model=m, task=task, separation=lab, **{k: r2[k] for k in (
                                "n_rows", "prevalence", "average_precision", "precision", "recall", "f1", "mcc")}))
                    gstats = {}
                    for yy, sc, g in zip(ys, ss, grp):
                        pos, neg = M.score_histogram(yy, sc)
                        tp, fp, fn, tn = M.confusion(yy, sc, t)
                        acc = gstats.get(g)
                        cur = [pos, neg, np.array([tp, fp, fn, tn])]
                        gstats[g] = cur if acc is None else [a + b for a, b in zip(acc, cur)]
                        if len(yy) and yy.any():
                            per_chain.append(dict(model=m, task=task, pdb_id=g, n=len(yy), positives=int(yy.sum()),
                                                  ap=float(M.average_precision_score(yy, sc)),
                                                  **{k: v for k, v in M.from_confusion(tp, fp, fn, tn).items() if k in ("precision", "recall", "f1")}))
                    stats[(m, task)] = gstats
    df = pd.DataFrame(rows)
    # paired grouped bootstrap of selection score (mean AP of the two cumulative tasks)
    groups = sorted({g for v in stats.values() for g in v})
    boot = {}
    for m in RES_MODELS:
        vals = []
        for task in ("le_4p55", "le_4p75"):
            gs = stats[(m, task)]
            vals.append(M.grouped_bootstrap(groups, gs, lambda acc: M.ap_from_histogram(acc[0], acc[1]),
                                            cfg["N_BOOTSTRAP"], seed=cfg["SEED"]))
        boot[m] = 0.5 * (np.asarray(vals[0]) + np.asarray(vals[1]))
    point = {m: float(0.5 * (df[(df.model == m) & (df.task == "residue_le_4p55") & (df.probabilities == "cal")].average_precision.iloc[0] +
                             df[(df.model == m) & (df.task == "residue_le_4p75") & (df.probabilities == "cal")].average_precision.iloc[0]))
             for m in RES_MODELS}
    for m in RES_MODELS:
        lo, hi = M.ci(boot[m])
        df.loc[df.model == m, "selection_score_point"] = point[m]
        df.loc[df.model == m, "selection_score_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
    # per-task bootstrap CI for F1 at the F1-optimal threshold and AP
    ci_rows = []
    for (m, task), gs in stats.items():
        apb = M.grouped_bootstrap(groups, gs, lambda acc: M.ap_from_histogram(acc[0], acc[1]), cfg["N_BOOTSTRAP"], cfg["SEED"])
        f1b = M.grouped_bootstrap(groups, gs, lambda acc: M.from_confusion(*acc[2])["f1"], cfg["N_BOOTSTRAP"], cfg["SEED"])
        ci_rows.append(dict(model=m, task=task, ap_ci95=M.ci(apb), f1_ci95=M.ci(f1b), n_pdb_groups=len(groups)))
    chosen, best, evidence = _pick_simplest(boot, point, SIMPLICITY_RES, log, "residue model")
    return df, pd.DataFrame(per_chain), pd.DataFrame(strata), pd.DataFrame(ci_rows), chosen, best, evidence


def _atom_rows(ch, R, D, tau, smooth, calibrated=True, filtered=True):
    """System-level atom-pair scores for one validation chain (observed atoms only)."""
    obs = ch["a_obs"]
    U = ch["U_idx"]
    aU = ch["a_U"]
    c45 = ch[f"res_{R}_c45" if calibrated else f"res_{R}_raw45"].astype(np.float64)[U][aU]
    c25 = ch[f"res_{R}_c25" if calibrated else f"res_{R}_raw25"].astype(np.float64)[U][aU]
    cand = (ch[f"res_{R}_c45"].astype(np.float64)[U][aU] >= tau) if filtered else np.ones(len(aU), bool)
    if D == "D0":
        p_in, p_tr = c25, np.clip(c45 - c25, 0, 1)
    else:
        q25 = ch[f"atom_{D}_{'q25' if calibrated else 'raw25'}"].astype(np.float64)
        q45 = ch[f"atom_{D}_{'q45' if calibrated else 'raw45'}"].astype(np.float64)
        p_in, p_tr, _ = combine_hierarchical(c45, q25, q45)
    p_in = np.where(cand, p_in, 0.0)
    p_tr = np.where(cand, p_tr, 0.0)
    out = dict(p_in=p_in[obs], p_tr=p_tr[obs], cls=ch["a_cls"][obs], w=ch["a_w"][obs].astype(np.float64),
               c45=np.where(cand, c45, 0)[obs], cand=cand[obs], ai=ch["a_atom_i"][obs], aj=ch["a_atom_j"][obs])
    if smooth is not None:
        wbar = smooth["wbar"]
        ew = {"A": p_in + p_tr * wbar,
              "B": p_in + p_tr * ch["sm_B_what"].astype(np.float64),
              "C": np.where(cand, c45 * ch["sm_C_g" if calibrated else "sm_C_graw"].astype(np.float64), 0),
              "D": np.where(cand, c45 * ch["sm_D_e"].astype(np.float64), 0)}
        out["ew"] = {k: np.clip(v[obs], 0, 1) for k, v in ew.items()}
    return out


def atom_level(cfg, chains, R, tau, smooth, log):
    """System metrics (natural prevalence, exact accounting) for residue model R."""
    achains = [c for c in chains if "a_U" in c]
    rows, boot_stats = [], {}
    groups = sorted({str(c["pdb_id"]) for c in achains})
    for D in SIMPLICITY_ATOM:
        for calibrated in (True, False):
            Y = {t: [] for t in ("in", "cum", "tr")}
            S = {t: [] for t in ("in", "cum", "tr")}
            W = []
            gst = {}
            for ch in achains:
                r = _atom_rows(ch, R, D, tau, None, calibrated)
                extra = int(ch["n_obs_atom_pairs_total"] - ch["n_obs_atom_pairs_in_U"])
                cls = np.r_[r["cls"], 0]
                wts = np.r_[np.ones(len(r["cls"])), extra]
                p_in, p_tr = np.r_[r["p_in"], 0], np.r_[r["p_tr"], 0]
                for t, y, s in (("in", cls == 1, p_in), ("cum", cls >= 1, p_in + p_tr), ("tr", cls == 2, p_tr)):
                    Y[t].append(y); S[t].append(s)
                W.append(wts)
                if calibrated:
                    g = str(ch["pdb_id"])
                    h_in = M.score_histogram(cls == 1, p_in, wts)
                    h_cum = M.score_histogram(cls >= 1, p_in + p_tr, wts)
                    cur = [h_in[0], h_in[1], h_cum[0], h_cum[1]]
                    gst[g] = cur if g not in gst else [a + b for a, b in zip(gst[g], cur)]
            w = np.concatenate(W)
            for t, name in (("in", "atom_inner_le_4p55"), ("cum", "atom_cumulative_le_4p75"),
                            ("tr", "atom_transition_strip")):
                rep = M.binary_report(np.concatenate(Y[t]), np.concatenate(S[t]), w, name=name)
                rep.update(residue_model=R, atom_model=D, probabilities="cal" if calibrated else "raw")
                rows.append(rep)
            if calibrated:
                boot_stats[D] = gst
    df = pd.DataFrame(rows)
    point, boot = {}, {}
    for D in SIMPLICITY_ATOM:
        sel = df[(df.atom_model == D) & (df.probabilities == "cal")]
        point[D] = float(0.5 * (sel[sel.task == "atom_inner_le_4p55"].average_precision.iloc[0] +
                                sel[sel.task == "atom_cumulative_le_4p75"].average_precision.iloc[0]))
        boot[D] = 0.5 * (np.asarray(M.grouped_bootstrap(groups, boot_stats[D], lambda a: M.ap_from_histogram(a[0], a[1]),
                                                        cfg["N_BOOTSTRAP"], cfg["SEED"])) +
                         np.asarray(M.grouped_bootstrap(groups, boot_stats[D], lambda a: M.ap_from_histogram(a[2], a[3]),
                                                        cfg["N_BOOTSTRAP"], cfg["SEED"])))
        df.loc[df.atom_model == D, "selection_score_point"] = point[D]
        lo, hi = M.ci(boot[D])
        df.loc[df.atom_model == D, "selection_score_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
    chosen, best, evidence = _pick_simplest(boot, point, SIMPLICITY_ATOM, log, "atom model")
    # oracle-conditional metrics (inside true residue contacts) and candidate-filter recall
    cond_rows = []
    rec_res = []
    for D in ATOM_MODELS:
        ys25, ss25, ys45, ss45 = [], [], [], []
        for ch in achains:
            obs = ch["a_obs"]
            rcls = ch["res_cls"][ch["U_idx"]][ch["a_U"]][obs]
            m = rcls >= 1
            cls = ch["a_cls"][obs][m]
            ys25.append(cls == 1); ss25.append(ch[f"atom_{D}_q25"][obs][m].astype(np.float64))
            ys45.append(cls >= 1); ss45.append(ch[f"atom_{D}_q45"][obs][m].astype(np.float64))
        for nm, y, s in (("conditional_inner", ys25, ss25), ("conditional_le_4p75", ys45, ss45)):
            rep = M.binary_report(np.concatenate(y), np.concatenate(s), name=nm)
            rep.update(atom_model=D)
            cond_rows.append(rep)
    tot = {"res": 0, "res_kept": 0, "atom": 0, "atom_kept": 0}
    for ch in chains:
        c = ch["res_cls"] >= 1
        tot["res"] += int(c.sum())
        tot["res_kept"] += int((c & (ch[f"res_{R}_c45"].astype(np.float64) >= tau)).sum())
    for ch in achains:
        obs = ch["a_obs"]
        pos = ch["a_cls"][obs] >= 1
        keep = ch[f"res_{R}_c45"].astype(np.float64)[ch["U_idx"]][ch["a_U"]][obs] >= tau
        tot["atom"] += int(pos.sum())
        tot["atom_kept"] += int((pos & keep).sum())
    filt = dict(residue_model=R, tau_cand=tau, residue_contacts_le_4p75=tot["res"],
                residue_recall=tot["res_kept"] / max(1, tot["res"]), atom_pairs_le_4p75=tot["atom"],
                atom_recall=tot["atom_kept"] / max(1, tot["atom"]))
    return df, pd.DataFrame(cond_rows), filt, chosen, best, evidence


def smoothing_level(cfg, chains, R, D, tau, smooth, log):
    achains = [c for c in chains if "a_U" in c]
    rows, atom_rows, calib_rows = [], [], []
    groups = sorted({str(c["pdb_id"]) for c in achains})
    gst = {s: {} for s in SIMPLICITY_SMOOTH}
    for calibrated in (True, False):
        acc = {s: dict(err=[], y=[], p=[], cnt=0, ag_pred=[], ag_true=[]) for s in SIMPLICITY_SMOOTH}
        for ch in achains:
            r = _atom_rows(ch, R, D, tau, smooth, calibrated)
            extra = int(ch["n_obs_atom_pairs_total"] - ch["n_obs_atom_pairs_in_U"])
            nat = len(ch["atom_true_wsum"])
            true_sum = ch["atom_true_wsum"].astype(np.float64)
            obs_atoms = np.isfinite(true_sum)
            for s, ew in r["ew"].items():
                a = acc[s]
                a["y"].append(r["w"]); a["p"].append(ew); a["cnt"] += extra
                agg = np.zeros(nat)
                np.add.at(agg, r["ai"], ew)
                np.add.at(agg, r["aj"], ew)
                a["ag_pred"].append(agg[obs_atoms]); a["ag_true"].append(true_sum[obs_atoms])
                if calibrated:
                    g = str(ch["pdb_id"])
                    cur = [np.array([np.abs(agg[obs_atoms] - true_sum[obs_atoms]).sum(), obs_atoms.sum()])]
                    gst[s][g] = cur if g not in gst[s] else [cur[0] + gst[s][g][0]]
        for s, a in acc.items():
            y, p = np.concatenate(a["y"]), np.concatenate(a["p"])
            n_all = len(y) + a["cnt"]
            mae_all = np.abs(p - y).sum() / n_all
            rmse_all = np.sqrt(((p - y) ** 2).sum() / n_all)
            rel = (y > 0) | (p > 0.01)
            rep = M.regression_report(y[rel], p[rel], name="pair_expected_weight_relevant_rows")
            tr = (y > 0) & (y < 1)
            rep_tr = M.regression_report(y[tr], p[tr], name="transition_pairs") if tr.any() else {}
            ag_p, ag_t = np.concatenate(a["ag_pred"]), np.concatenate(a["ag_true"])
            rep_ag = M.regression_report(ag_t, ag_p, name="per_atom_sum")
            rows.append(dict(method=s, probabilities="cal" if calibrated else "raw", residue_model=R, atom_model=D,
                             pair_mae_all_observed_pairs=mae_all, pair_rmse_all_observed_pairs=rmse_all,
                             pair_mae_relevant=rep["mae"], pair_rmse_relevant=rep["rmse"],
                             pair_pearson_relevant=rep.get("pearson_unweighted_rows"),
                             pair_spearman_relevant=rep.get("spearman_unweighted_rows"),
                             transition_pairs_mae=rep_tr.get("mae"), transition_pairs_bias=rep_tr.get("bias"),
                             atom_sum_mae=rep_ag["mae"], atom_sum_rmse=rep_ag["rmse"], atom_sum_bias=rep_ag["bias"],
                             atom_sum_pearson=rep_ag.get("pearson_unweighted_rows"),
                             atom_sum_true_mean=float(ag_t.mean()), atom_sum_pred_mean=float(ag_p.mean()),
                             n_pairs_stored=len(y), n_pairs_total=n_all, n_atoms=len(ag_t)))
            if calibrated:
                for b in M.expected_weight_calibration(p[rel], y[rel]):
                    calib_rows.append(dict(method=s, **b))
    df = pd.DataFrame(rows)
    point = {s: -float(df[(df.method == s) & (df.probabilities == "cal")].atom_sum_mae.iloc[0]) for s in SIMPLICITY_SMOOTH}
    boot = {s: -np.asarray(M.grouped_bootstrap(groups, gst[s], lambda a: a[0][0] / max(a[0][1], 1),
                                               cfg["N_BOOTSTRAP"], cfg["SEED"])) for s in SIMPLICITY_SMOOTH}
    chosen, best, evidence = _pick_simplest(boot, point, SIMPLICITY_SMOOTH, log, "smoothing method")
    return df, pd.DataFrame(calib_rows), chosen, best, evidence


def atom_separation_strata(chains, R, D, tau):
    """Atom-level metrics of the selected system by residue sequence separation (exact
    accounting per stratum: unstored observed atom pairs enter as zero-score negatives)."""
    acc = {}
    for ch in [c for c in chains if "a_U" in c and "n_obs_atoms_per_res" in c]:
        r = _atom_rows(ch, R, D, tau, None, True)
        sep_rows = ch["res_sep"][ch["U_idx"]][ch["a_U"]][ch["a_obs"]]
        st_rows = M.separation_stratum(sep_rows)
        n = ch["n_obs_atoms_per_res"].astype(np.int64)
        L = len(n)
        pi, pj = np.triu_indices(L, 1)
        st_all = M.separation_stratum(pj - pi)
        tot = pd.Series(n[pi] * n[pj]).groupby(st_all).sum()
        for lab in np.unique(st_all):
            m = st_rows == lab
            extra = int(tot.get(lab, 0) - m.sum())
            a = acc.setdefault(lab, dict(y_in=[], y_cum=[], s_in=[], s_cum=[], w=[]))
            a["y_in"].append(np.r_[r["cls"][m] == 1, False]); a["y_cum"].append(np.r_[r["cls"][m] >= 1, False])
            a["s_in"].append(np.r_[r["p_in"][m], 0.0]); a["s_cum"].append(np.r_[(r["p_in"] + r["p_tr"])[m], 0.0])
            a["w"].append(np.r_[np.ones(int(m.sum())), max(extra, 0)])
    rows = []
    for lab, a in sorted(acc.items()):
        w = np.concatenate(a["w"])
        for task, y, s in (("atom_inner_le_4p55", a["y_in"], a["s_in"]), ("atom_cumulative_le_4p75", a["y_cum"], a["s_cum"])):
            yy = np.concatenate(y)
            if yy.any():
                rep = M.binary_report(yy, np.concatenate(s), w, name=task)
                rows.append(dict(separation=lab, residue_model=R, atom_model=D, **{k: rep[k] for k in (
                    "task", "weighted_n", "positives", "prevalence", "average_precision", "precision", "recall", "f1", "mcc")}))
    return pd.DataFrame(rows)


def region_thresholds(chains, R, D, tau):
    """Inner threshold: F1-optimal on p_inner.  Transition threshold: F1-optimal for the
    transition class on p_transition among pairs NOT predicted inner.  Mutually exclusive."""
    achains = [c for c in chains if "a_U" in c]
    P_in, P_tr, C, W = [], [], [], []
    for ch in achains:
        r = _atom_rows(ch, R, D, tau, None, True)
        extra = int(ch["n_obs_atom_pairs_total"] - ch["n_obs_atom_pairs_in_U"])
        P_in.append(np.r_[r["p_in"], 0]); P_tr.append(np.r_[r["p_tr"], 0])
        C.append(np.r_[r["cls"], 0]); W.append(np.r_[np.ones(len(r["cls"])), extra])
    p_in, p_tr, cls, w = map(np.concatenate, (P_in, P_tr, C, W))
    t_in, _ = M.best_f1_threshold(cls == 1, p_in, w)
    t_cum, _ = M.best_f1_threshold(cls >= 1, p_in + p_tr, w)
    rest = p_in < t_in
    t_tr, _ = M.best_f1_threshold((cls == 2)[rest], p_tr[rest], w[rest])
    region = assign_regions(p_in, p_tr, t_in, t_tr)
    cm = np.zeros((3, 3))
    for tc in range(3):
        for pc in range(3):
            cm[tc, pc] = w[(cls == tc) & (region == pc)].sum()
    per = {}
    for c, nm in ((REGION_INNER, "inner"), (REGION_TRANSITION, "transition")):
        per[nm] = M.from_confusion(*M.confusion(cls == c, (region == c).astype(float), 0.5, w))
    return dict(t_inner=float(t_in), t_transition=float(t_tr), t_cumulative=float(t_cum),
                confusion_matrix_rows_true_cols_pred=dict(labels=["outside", "inner", "transition"], matrix=cm.tolist()),
                region_metrics=per)


def comparator_level(chains, R, D, tau):
    rows = []
    comp = [c for c in chains if "a_U792_p25" in c]
    if not comp:
        return pd.DataFrame()
    for label, fn in (("U792_unconditional_792feat", lambda ch: ch["a_U792_p25"].astype(np.float64)),
                      (f"hierarchical_{R}_{D}_filtered", lambda ch: _atom_rows_all(ch, R, D, tau, True)),
                      (f"hierarchical_{R}_{D}_unfiltered", lambda ch: _atom_rows_all(ch, R, D, tau, False))):
        ys, ss = [], []
        for ch in comp:
            obs = ch["a_obs"]
            ys.append(ch["a_cls"][obs] == 1)
            ss.append(fn(ch)[obs])
        rep = M.binary_report(np.concatenate(ys), np.concatenate(ss), name="atom_inner_le_4p55_exhaustive")
        rep.update(system=label, n_chains=len(comp))
        rows.append(rep)
    return pd.DataFrame(rows)


def _atom_rows_all(ch, R, D, tau, filtered):
    U, aU = ch["U_idx"], ch["a_U"]
    c45 = ch[f"res_{R}_c45"].astype(np.float64)[U][aU]
    if D == "D0":
        p = ch[f"res_{R}_c25"].astype(np.float64)[U][aU]
    else:
        p, _, _ = combine_hierarchical(c45, ch[f"atom_{D}_q25"].astype(np.float64), ch[f"atom_{D}_q45"].astype(np.float64))
    if filtered:
        p = np.where(c45 >= tau, p, 0.0)
    return p


def intra_prior_level(chains, prior):
    lut = {(int(a), int(b)): (pi, pt, mw) for a, b, pi, pt, mw in
           zip(prior.ra_i, prior.ra_j, prior.p_inner, prior.p_transition, prior.mean_weight)}
    ys, ss, ws, es = [], [], [], []
    for ch in chains:
        if "i_ra_i" not in ch:
            continue
        v = np.array([lut.get((int(a), int(b)), (0.0, 0.0, 0.0)) for a, b in zip(ch["i_ra_i"], ch["i_ra_j"])]).reshape(-1, 3)
        ys.append(ch["i_cls"]); ss.append(v[:, 0]); ws.append(ch["i_w"]); es.append(v[:, 2])
    if not ys:
        return {}
    y = np.concatenate(ys)
    rep = M.binary_report(y == 1, np.concatenate(ss), name="intra_residue_inner_prior")
    rr = M.regression_report(np.concatenate(ws), np.concatenate(es), name="intra_residue_expected_weight")
    return dict(classification=rep, expected_weight=rr)


def group_aggregation_level(cfg, chains, R, D, tau, smooth, method, log):
    """Validate max-aggregation approximations with PROVISIONAL groups and unit F_b."""
    gmap = group_lookup(provisional_groups())
    out = []
    for ch in [c for c in chains if "a_U" in c]:
        r = _atom_rows(ch, R, D, tau, smooth, True)
        ra = ch["atom_ra"]
        from .atomfeat import RESATOM_AA, RESATOM_NAME
        aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))[RESATOM_AA[ra]]
        nm = RESATOM_NAME[ra]
        grp = np.array([gmap.get((x, y), "") for x, y in zip(aa, nm)])
        res = ch["atom_res_idx"]
        ew = r["ew"][method]
        rows = []
        for t, e in ((r["ai"], r["aj"]), (r["aj"], r["ai"])):
            rows.append(pd.DataFrame(dict(group_key=[f"{a}|{b}" for a, b in zip(res[t], grp[t])], env_atom=e,
                                          e_w=ew, p_in=r["p_in"], p_tr=r["p_tr"], w=r["w"])))
        df = pd.concat(rows, ignore_index=True)
        df = df[~df.group_key.str.endswith("|")]
        if df.empty:
            continue
        agg = aggregate_group_environment(df, smooth["wbar"])
        truth = df.groupby(["group_key", "env_atom"]).w.max().rename("true_max").reset_index()
        agg = agg.merge(truth, on=["group_key", "env_atom"], how="outer").fillna(0.0)
        hp = agg.groupby("group_key")[["true_max", "max_expected", "independent_expected_max", "sum_upper_bound"]].sum()
        hp["pdb_id"] = str(ch["pdb_id"])
        out.append(hp.reset_index())
    if not out:
        return pd.DataFrame(), pd.DataFrame()
    allg = pd.concat(out, ignore_index=True)
    summ = []
    for meth in ("max_expected", "independent_expected_max", "sum_upper_bound"):
        r = M.regression_report(allg.true_max, allg[meth], name=f"group_unit_hpy_{meth}")
        r["method"] = meth
        summ.append(r)
    return allg, pd.DataFrame(summ)


def existing_frozen_selection(cfg, log=print):
    """The frozen selection already on Drive, or None.  Re-freezing writes a NEW bundle file whose
    SHA-256 differs (it stores the freeze time), which would make every S4 chain predicted with the old
    bundle look stale.  So an existing bundle is always reused unless OVERWRITE=True."""
    final = P(cfg, "models", "final")
    bpath, jpath = final / "frozen_bundle.joblib", final / "frozen_selection.json"
    if cfg.get("OVERWRITE") or not (bpath.exists() and jpath.exists()):
        return None
    sel = read_json(jpath)
    sha = sha256_file(bpath)
    if sel.get("bundle_sha256") not in (None, sha):
        raise RuntimeError("frozen_bundle.joblib does not match frozen_selection.json (hash differs). Do not "
                           "continue: restore the matching pair of files or set OVERWRITE=True to re-freeze.")
    if sel.get("run_signature") != cfg.get("RUN_SIGNATURE"):
        log(f"NOTE: frozen bundle was built under run signature {sel.get('run_signature')} "
            f"(current {cfg.get('RUN_SIGNATURE')}); it is reused unchanged.")
    log(f"Frozen bundle already exists (frozen {sel.get('frozen_at')}, sha {sha[:12]}): REUSED, not re-frozen")
    return sel


def select_and_freeze(cfg, log):
    prev = existing_frozen_selection(cfg, log)
    if prev is not None:
        return prev
    man = pd.read_csv(P(cfg, "validation_results", "validation_pass_manifest.csv"))
    ok = man[man.status.isin(["ok", "reused"])]
    chains = [_load_chain(f) for f in ok.file]
    if not chains:
        raise RuntimeError("No validation chains available")
    C = load_candidates(cfg)
    tau_all = C["report"]["candidate_thresholds_calibration_fold"]
    vdir = P(cfg, "validation_results")
    res_df, res_chain, res_strata, res_ci, R, R_best, R_ev = residue_level(cfg, chains, log)
    for name, d in (("residue_model_comparison.csv", res_df), ("residue_per_chain.csv", res_chain),
                    ("residue_by_separation.csv", res_strata), ("residue_bootstrap_ci.csv", res_ci)):
        atomic_to_csv(d, vdir / name)
    tau = float(tau_all[R])
    atom_df, cond_df, filt, D, D_best, D_ev = atom_level(cfg, chains, R, tau, C["smooth"], log)
    atomic_to_csv(atom_df, vdir / "atom_system_comparison.csv")
    atomic_to_csv(cond_df, vdir / "atom_conditional_comparison.csv")
    atomic_to_csv(atom_separation_strata(chains, R, D, tau), vdir / "atom_by_separation.csv")
    sm_df, sm_cal, S, S_best, S_ev = smoothing_level(cfg, chains, R, D, tau, C["smooth"], log)
    atomic_to_csv(sm_df, vdir / "smoothing_comparison.csv")
    atomic_to_csv(sm_cal, vdir / "smoothing_expected_weight_calibration.csv")
    thr = region_thresholds(chains, R, D, tau)
    comp = comparator_level(chains, R, D, tau)
    atomic_to_csv(comp, vdir / "unfiltered_comparator.csv")
    intra = intra_prior_level(chains, C["prior"])
    grp_all, grp_sum = group_aggregation_level(cfg, chains, R, D, tau, C["smooth"], S, log)
    atomic_to_csv(grp_sum, vdir / "group_aggregation_provisional_groups.csv")
    rsel = res_df[(res_df.model == R) & (res_df.probabilities == "cal")]
    thresholds = dict(residue_le_4p55=float(rsel[rsel.task == "residue_le_4p55"].threshold.iloc[0]),
                      residue_le_4p75=float(rsel[rsel.task == "residue_le_4p75"].threshold.iloc[0]),
                      baseline_A_raw_le_4p55=float(res_df[(res_df.model == "A") & (res_df.probabilities == "raw") &
                                                          (res_df.task == "residue_le_4p55")].threshold.iloc[0]),
                      baseline_A_cal_le_4p55=float(res_df[(res_df.model == "A") & (res_df.probabilities == "cal") &
                                                          (res_df.task == "residue_le_4p55")].threshold.iloc[0]),
                      atom_inner=thr["t_inner"], atom_transition=thr["t_transition"],
                      atom_cumulative_le_4p75=thr["t_cumulative"], candidate_tau=tau)
    final = P(cfg, "models", "final")
    final.mkdir(parents=True, exist_ok=True)
    bundle = dict(residue_model=C["res"][R], baseline_A=C["res"]["A"], atom_model=(C["atom"][D] if D != "D0" else None),
                  atom_model_name=D, residue_model_name=R, smoothing_method=S, smoothing=C["smooth"], pca=C["pca"],
                  intra_prior=C["prior"], thresholds=thresholds, switch_kind=cfg["SWITCH_FUNCTION"],
                  feature_schema=cfg["FEATURE_SCHEMA_660"], schema_version=cfg["SCHEMA_VERSION"],
                  run_signature=cfg["RUN_SIGNATURE"], frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                  s4_used_for_any_decision=False)
    bpath = final / "frozen_bundle.joblib"
    joblib.dump(bundle, bpath)
    sel = dict(residue_model=R, residue_model_best_point=R_best, residue_evidence=R_ev,
               atom_model=D, atom_model_best_point=D_best, atom_evidence=D_ev,
               smoothing_method=S, smoothing_best_point=S_best, smoothing_evidence=S_ev,
               thresholds=thresholds, region_assignment=thr, candidate_filter_validation=filt,
               intra_residue_prior_validation=intra, n_validation_chains=len(chains),
               n_validation_atom_chains=sum("a_U" in c for c in chains),
               bundle_file=str(bpath), bundle_sha256=sha256_file(bpath), run_signature=cfg["RUN_SIGNATURE"],
               selection_rule="simplest candidate whose paired PDB-grouped bootstrap score difference to the best "
                              "has a 95% interval including 0; scores: residue = mean AP(<=4.55, <=4.75); atom = mean "
                              "AP(inner, cumulative <=4.75) at natural prevalence; smoothing = per-atom summed "
                              "expected-weight MAE",
               s4_used_for_any_decision=False, frozen_at=bundle["frozen_at"])
    atomic_write_json(final / "frozen_selection.json", sel)
    log(f"FROZEN: residue={R}, atom={D}, smoothing={S}, thresholds={thresholds}")
    return sel


# ----------------------------------------------------------------------------
# Post-prediction rHpy1 smoothing (inner neighbours as-is, strip neighbours smoothed):
# compare strip-weight modes on S2 VALIDATION with the FROZEN models/thresholds, then freeze.
# ----------------------------------------------------------------------------

def posthoc_level(cfg, chains, R, D, tau, smooth, thresholds, S, log):
    """Truth per observed atom pair: s* = 1 (d <= 4.55), w(d) (strip), 0 (outside).
    Prediction: hard regions from the frozen thresholds; inner -> 1, strip -> mode weight.
    Main score: per-atom smoothed-count MAE  |sum_j s_ij - sum_j s*_ij| over observed atoms."""
    from .postsmooth import MODES, REFERENCE_MODES, midpoint_weight
    achains = [c for c in chains if "a_U" in c]
    t_in, t_tr = thresholds["atom_inner"], thresholds["atom_transition"]
    wbar, kind = float(smooth["wbar"]), cfg["SWITCH_FUNCTION"]
    w_mid = midpoint_weight(kind)
    schemes = list(MODES) + list(REFERENCE_MODES) + ["oracle_exact_strip_weight", f"soft_expected_weight_{S}"]
    acc = {m: dict(err=0.0, sq=0.0, bias=0.0, n=0, pred=[], true=[]) for m in schemes}
    gst = {m: {} for m in schemes}
    comp = dict(pred_inner=np.zeros(3), pred_strip=np.zeros(3))
    strip_err = {m: [] for m in schemes}
    for ch in achains:
        r = _atom_rows(ch, R, D, tau, smooth, True)
        obs = ch["a_obs"]
        what = ch["sm_B_what"].astype(np.float64)[obs]
        p_in, p_tr, cls, w_true = r["p_in"], r["p_tr"], r["cls"], r["w"]
        reg = assign_regions(p_in, p_tr, t_in, t_tr)
        reg[(p_in + p_tr) < cfg["STORE_MIN_PROB"]] = 0          # same storage floor as at S4 inference
        for c in range(3):
            comp["pred_inner"][c] += int(((reg == 1) & (cls == c)).sum())
            comp["pred_strip"][c] += int(((reg == 2) & (cls == c)).sum())
        st = reg == 2
        weights = {}
        for m in schemes:
            s = (reg == 1).astype(np.float64)
            if m == "midpoint":
                s[st] = w_mid
            elif m == "wbar":
                s[st] = wbar
            elif m == "conditional":
                s[st] = np.clip(what[st], 0, 1)
            elif m == "hard_4p75":
                s[st] = 1.0
            elif m == "hard_4p55":
                pass
            elif m == "oracle_exact_strip_weight":                # NOT deployable: uses true distances
                s[st] = w_true[st]
            else:
                s = r["ew"][S]
            weights[m] = s
        nat = len(ch["atom_true_wsum"])
        true_sum = ch["atom_true_wsum"].astype(np.float64)
        ok = np.isfinite(true_sum)
        g = str(ch["pdb_id"])
        for m, s in weights.items():
            agg = np.zeros(nat)
            np.add.at(agg, r["ai"], s)
            np.add.at(agg, r["aj"], s)
            e = agg[ok] - true_sum[ok]
            a = acc[m]
            a["err"] += np.abs(e).sum(); a["sq"] += (e ** 2).sum(); a["bias"] += e.sum(); a["n"] += int(ok.sum())
            a["pred"].append(agg[ok]); a["true"].append(true_sum[ok])
            cur = np.array([np.abs(e).sum(), ok.sum()])
            gst[m][g] = cur if g not in gst[m] else gst[m][g] + cur
            strip_err[m].append(np.c_[s[st], w_true[st], cls[st]])
    rows = []
    for m in schemes:
        a = acc[m]
        pr, tr = np.concatenate(a["pred"]), np.concatenate(a["true"])
        se = np.concatenate(strip_err[m]) if strip_err[m] else np.empty((0, 3))
        tstrip = se[:, 2] == 2 if len(se) else np.zeros(0, bool)
        boot = M.grouped_bootstrap(sorted(gst[m]), {k: [v] for k, v in gst[m].items()},
                                   lambda z: z[0][0] / max(z[0][1], 1), cfg["N_BOOTSTRAP"], cfg["SEED"])
        lo, hi = M.ci(boot)
        rows.append(dict(scheme=m, deployable=m in MODES,
                         atom_count_mae=a["err"] / max(a["n"], 1), atom_count_mae_ci95=f"[{lo:.4f}, {hi:.4f}]",
                         atom_count_rmse=float(np.sqrt(a["sq"] / max(a["n"], 1))), atom_count_bias=a["bias"] / max(a["n"], 1),
                         atom_count_pearson=float(np.corrcoef(pr, tr)[0, 1]) if len(pr) > 2 and pr.std() > 0 else np.nan,
                         true_mean_count=float(tr.mean()) if len(tr) else np.nan,
                         pred_mean_count=float(pr.mean()) if len(pr) else np.nan,
                         predicted_strip_pairs=int(len(se)),
                         strip_weight_mae_all_predicted_strip=float(np.abs(se[:, 0] - se[:, 1]).mean()) if len(se) else np.nan,
                         strip_weight_mae_true_strip_only=float(np.abs(se[tstrip, 0] - se[tstrip, 1]).mean()) if tstrip.any() else np.nan,
                         n_atoms=a["n"], residue_model=R, atom_model=D, wbar=wbar, midpoint_weight=w_mid))
    df = pd.DataFrame(rows)
    composition = pd.DataFrame([dict(predicted=k, truly_outside=int(v[0]), truly_inner=int(v[1]), truly_strip=int(v[2]),
                                     fraction_correct=float(v[1 if k == "pred_inner" else 2] / max(v.sum(), 1)))
                                for k, v in comp.items()])
    point = {m: -float(df[df.scheme == m].atom_count_mae.iloc[0]) for m in MODES}
    boots = {m: -np.asarray(M.grouped_bootstrap(sorted(gst[m]), {k: [v] for k, v in gst[m].items()},
                                                lambda z: z[0][0] / max(z[0][1], 1), cfg["N_BOOTSTRAP"], cfg["SEED"]))
             for m in MODES}
    chosen, best, evidence = _pick_simplest(boots, point, list(MODES), log, "post-hoc strip weight")
    return df, composition, chosen, best, evidence


def freeze_posthoc_smoothing(cfg, log):
    """Choose the strip-weight mode of the post-prediction rHpy1 smoothing on S2 validation and freeze it."""
    from .postsmooth import frozen_path, midpoint_weight
    final = P(cfg, "models", "final")
    bpath = final / "frozen_bundle.joblib"
    sha = sha256_file(bpath)
    prev = read_json(frozen_path(cfg))
    if prev and prev.get("bundle_sha256") == sha and not cfg.get("OVERWRITE"):
        log(f"post-hoc smoothing already frozen for this bundle: mode={prev['mode']}")
        return prev
    sel = read_json(final / "frozen_selection.json")
    B = joblib.load(bpath)
    man = pd.read_csv(P(cfg, "validation_results", "validation_pass_manifest.csv"))
    chains = [_load_chain(f) for f in man[man.status.isin(["ok", "reused"])].file]
    R, D, S, th = sel["residue_model"], sel["atom_model"], sel["smoothing_method"], sel["thresholds"]
    df, comp, mode, best, ev = posthoc_level(cfg, chains, R, D, float(th["candidate_tau"]), B["smoothing"], th, S, log)
    vdir = P(cfg, "validation_results")
    atomic_to_csv(df, vdir / "posthoc_smoothing_comparison.csv")
    atomic_to_csv(comp, vdir / "posthoc_region_composition.csv")
    out = dict(mode=mode, best_point=best, evidence=ev, wbar=float(B["smoothing"]["wbar"]),
               midpoint_weight=midpoint_weight(cfg["SWITCH_FUNCTION"]), switch_kind=cfg["SWITCH_FUNCTION"],
               inner_weight=1.0, region_thresholds=dict(atom_inner=th["atom_inner"], atom_transition=th["atom_transition"]),
               store_min_prob=cfg["STORE_MIN_PROB"], bundle_sha256=sha, run_signature=cfg["RUN_SIGNATURE"],
               selection_rule="simplest of (midpoint, wbar, conditional) whose paired PDB-grouped bootstrap "
                              "difference in per-atom smoothed-count MAE to the best has a 95% interval including 0",
               n_validation_chains=len(chains), s4_used_for_any_decision=False,
               frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_write_json(frozen_path(cfg), out)
    log(f"post-hoc rHpy1 smoothing FROZEN on S2 validation: strip weight mode = {mode}")
    return out
