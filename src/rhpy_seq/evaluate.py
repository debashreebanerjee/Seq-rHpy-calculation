"""External S4 evaluation of FROZEN predictions against S4 structures.

Runs strictly after s4_predict: predictions are read from disk and compared with
labels; nothing here can feed back into the models, thresholds or calibration.
Pooled AP / ROC-AUC use mergeable 4096-bin score histograms (exact per-chain AP is
also reported; the histogram discretisation error is measured on a chain subset).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .atomfeat import intra_residue_atom_pairs
from .chemistry import build_chain_atom_table, n_inter_residue_atom_pairs
from .config import P
from .io_utils import atomic_to_csv, atomic_write_json, load_npz_checked, read_json, safe_name
from .sampling import all_residue_pairs, atom_pair_distance_lookup, classes_from_distance
from .switching import switching_weight


class Acc:
    """Additive accumulator for one binary task: histograms + confusion + sums."""

    def __init__(self, threshold):
        nb = len(M.HIST_EDGES) - 1
        self.t = threshold
        self.pos = np.zeros(nb)
        self.neg = np.zeros(nb)
        self.cm = np.zeros(4)
        self.brier = 0.0
        self.ll = 0.0
        self.n = 0.0
        self.fixed = np.zeros((20, 3))  # sum_w, sum_p, sum_y per fixed-width bin

    def add(self, y, s, w=None):
        y = np.asarray(y).astype(bool)
        s = np.clip(np.asarray(s, dtype=np.float64), 0, 1)
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
        p, n = M.score_histogram(y, s, w)
        self.pos += p
        self.neg += n
        self.cm += np.array(M.confusion(y, s, self.t, w))
        self.brier += float((w * (s - y) ** 2).sum())
        sc = np.clip(s, 1e-7, 1 - 1e-7)
        self.ll += float(-(w * (y * np.log(sc) + (~y) * np.log(1 - sc))).sum())
        self.n += float(w.sum())
        b = np.minimum((s * 20).astype(int), 19)
        np.add.at(self.fixed, b, np.c_[w, w * s, w * y])

    def __iadd__(self, o):
        for k in ("pos", "neg", "cm", "fixed"):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        self.brier += o.brier
        self.ll += o.ll
        self.n += o.n
        return self

    def report(self, name):
        r = dict(task=name, weighted_n=self.n, positives=float(self.pos.sum()),
                 prevalence=float(self.pos.sum() / max(self.n, 1)),
                 average_precision_hist=M.ap_from_histogram(self.pos, self.neg),
                 roc_auc_hist=M.roc_auc_from_histogram(self.pos, self.neg), frozen_threshold=self.t,
                 brier=self.brier / max(self.n, 1), log_loss=self.ll / max(self.n, 1))
        r.update(M.from_confusion(*self.cm))
        f = self.fixed
        nz = f[:, 0] > 0
        r["ece_20_fixed_bins"] = float((f[nz, 0] / f[nz, 0].sum() * np.abs(f[nz, 1] / f[nz, 0] - f[nz, 2] / f[nz, 0])).sum()) if nz.any() else np.nan
        return r


def _label(cfg, uid):
    return load_npz_checked(P(cfg, "pdb_ground_truth", "S4", f"{safe_name(uid)}.npz"))


def s4_evaluate(cfg, log, s4, bundle):
    th = bundle["thresholds"]
    man = pd.read_csv(P(cfg, "s4_test_results", "prediction_manifest.csv"))
    audit = pd.read_csv(P(cfg, "s4_test_results", "s4_structure_mapping_audit.csv"))
    ok_lab = set(audit[audit.status == "ok"].chain_uid)
    sim = pd.read_csv(P(cfg, "datasets", "s4_similarity_to_s2.csv")).set_index("chain_uid")
    pred_ok = man[man.status.astype(str).str.startswith("ok")]
    tasks = {"residue_le_4p55_selected": th["residue_le_4p55"], "residue_le_4p75_selected": th["residue_le_4p75"],
             "residue_le_4p55_baselineA_raw": th["baseline_A_raw_le_4p55"],
             "residue_le_4p55_baselineA_cal": th["baseline_A_cal_le_4p55"],
             "atom_inner_le_4p55": th["atom_inner"], "atom_cumulative_le_4p75": th["atom_cumulative_le_4p75"],
             "atom_transition_strip": th["atom_transition"]}
    strata = {}
    per_chain, per_group = [], {}
    sm_rows = []
    ph_rows = []
    ph = read_json(P(cfg, "models", "final", "posthoc_smoothing.json"))      # frozen on S2 (may be absent)
    exact_check = []
    rng = np.random.default_rng(cfg["SEED"])
    n_eval = 0
    for r in pred_ok.itertuples():
        if r.chain_uid not in ok_lab:
            continue
        lab = _label(cfg, r.chain_uid)
        pr = load_npz_checked(P(cfg, "s4_test_results", "predictions", f"{safe_name(r.chain_uid)}.npz"))
        if lab is None or pr is None or str(lab["sequence"]) != str(pr["sequence"]):
            continue
        n_eval += 1
        L = int(lab["L"])
        bin_ = sim.at[r.chain_uid, "similarity_bin"] if r.chain_uid in sim.index else "unknown"
        keys = ["all", f"similarity:{bin_}", "length:>1022" if L > cfg["ESM_MAX_RESIDUES"] else "length:<=1022"]
        accs = {k: Acc(v) for k, v in tasks.items()}
        if L >= 2:
            pi, pj, cls, _, known = all_residue_pairs(lab)
            sc = {n: pr[n].astype(np.float64) for n in ("c25", "c45", "baselineA_raw25", "baselineA_c25")}
            m = known & np.isfinite(sc["c45"])
            for task, arr, yfun in (("residue_le_4p55_selected", "c25", lambda c: c == 1),
                                    ("residue_le_4p75_selected", "c45", lambda c: c >= 1),
                                    ("residue_le_4p55_baselineA_raw", "baselineA_raw25", lambda c: c == 1),
                                    ("residue_le_4p55_baselineA_cal", "baselineA_c25", lambda c: c == 1)):
                accs[task].add(yfun(cls[m]), sc[arr][m])
            if (rng.random() < 0.2 or len(exact_check) < 5) and (cls[m] == 1).any():
                exact_check.append(dict(chain_uid=r.chain_uid,
                                        exact_ap=float(M.average_precision_score(cls[m] == 1, sc["c25"][m])),
                                        hist_ap=M.ap_from_histogram(*M.score_histogram(cls[m] == 1, sc["c25"][m]))))
            per_chain.append(dict(chain_uid=r.chain_uid, pdb_id=r.pdb_id, length=L, similarity_bin=bin_,
                                  residue_pairs_evaluated=int(m.sum()), residue_contacts_le_4p55=int((cls[m] == 1).sum()),
                                  residue_ap_le_4p55=float(M.average_precision_score(cls[m] == 1, sc["c25"][m])) if (cls[m] == 1).any() else np.nan,
                                  **{f"residue_{k}": v for k, v in M.from_confusion(*M.confusion(cls[m] == 1, sc["c25"][m], th["residue_le_4p55"])).items()
                                     if k in ("precision", "recall", "f1", "mcc")}))
        # ---- atom level ----
        atoms = pd.read_parquet(P(cfg, "s4_neighbourlists", "chains", f"{safe_name(r.chain_uid)}.parquet"))
        inter = atoms[atoms.scope == 0]
        seq = str(lab["sequence"])
        tab = build_chain_atom_table(seq)
        lab_index = {(int(s), str(n)): i for i, (s, n) in enumerate(zip(lab["atom_seq_idx"], lab["atom_name"]))}
        can2lab = np.array([lab_index.get((int(s), str(n)), -1) for s, n in zip(tab["res_idx"], tab["atom_name"])], dtype=np.int64)
        la, lb = can2lab[inter.atom_i.to_numpy()], can2lab[inter.atom_j.to_numpy()]
        obs = (la >= 0) & (lb >= 0)
        d = np.full(len(la), np.nan)
        d[obs] = atom_pair_distance_lookup(lab, la[obs], lb[obs])
        acls = classes_from_distance(d)[obs]
        p_in, p_tr, ew = inter.p_in.to_numpy()[obs], inter.p_tr.to_numpy()[obs], inter.ew.to_numpy()[obs]
        tot_pairs = n_inter_residue_atom_pairs(lab["n_atoms_per_res"].astype(np.int64))
        lab_cls = classes_from_distance(lab["pair_d"])
        un_in = int((lab_cls == 1).sum() - (acls == 1).sum())
        un_tr = int((lab_cls == 2).sum() - (acls == 2).sum())
        un_neg = int(tot_pairs - obs.sum() - un_in - un_tr)
        z = np.zeros(3)
        for task, y, s, extra in (("atom_inner_le_4p55", acls == 1, p_in, (un_in, un_tr + un_neg)),
                                  ("atom_cumulative_le_4p75", acls >= 1, p_in + p_tr, (un_in + un_tr, un_neg)),
                                  ("atom_transition_strip", acls == 2, p_tr, (un_tr, un_in + un_neg))):
            a = accs[task]
            a.add(y, s)
            a.add(np.array([True, False]), z[:2], np.array(extra, dtype=float))
        # expected weights
        w_true = np.where(np.isfinite(d[obs]), switching_weight(np.nan_to_num(d[obs], nan=99), kind=bundle["switch_kind"]), 0.0)
        w_unstored = float(switching_weight(lab["pair_d"], kind=bundle["switch_kind"]).sum() - w_true.sum())
        nat = len(tab["res_idx"])
        agg = np.zeros(nat)
        np.add.at(agg, inter.atom_i.to_numpy(), inter.ew.to_numpy())
        np.add.at(agg, inter.atom_j.to_numpy(), inter.ew.to_numpy())
        tsum = np.zeros(len(lab["atom_seq_idx"]))
        wl = switching_weight(lab["pair_d"], kind=bundle["switch_kind"])
        np.add.at(tsum, lab["pair_i"], wl)
        np.add.at(tsum, lab["pair_j"], wl)
        obs_atoms = can2lab >= 0
        sm_rows.append(dict(chain_uid=r.chain_uid, pdb_id=r.pdb_id, similarity_bin=bin_,
                            pair_abs_err_sum=float(np.abs(ew - w_true).sum() + max(w_unstored, 0.0)),
                            pair_count=float(tot_pairs), atom_abs_err_sum=float(np.abs(agg[obs_atoms] - tsum[can2lab[obs_atoms]]).sum()),
                            atom_err_sum=float((agg[obs_atoms] - tsum[can2lab[obs_atoms]]).sum()),
                            atom_true_sum=float(tsum.sum()), atom_pred_sum=float(agg[obs_atoms].sum()),
                            n_atoms=int(obs_atoms.sum())))
        # post-prediction rHpy1 smoothing (inner = 1, strip = frozen strip weight) vs structural smoothed counts
        if ph:
            from .postsmooth import MODES, REFERENCE_MODES, rhpy1_weights
            reg_all = inter.region.to_numpy()
            has_ws = "ws" in inter.columns
            for mode in MODES + REFERENCE_MODES:
                if mode == "conditional" and not has_ws:
                    continue
                sw = rhpy1_weights(reg_all, mode, wbar=ph["wbar"], switch_kind=ph["switch_kind"],
                                   conditional=inter.ws.to_numpy() if mode == "conditional" else None)
                a2 = np.zeros(nat)
                np.add.at(a2, inter.atom_i.to_numpy(), sw)
                np.add.at(a2, inter.atom_j.to_numpy(), sw)
                e = a2[obs_atoms] - tsum[can2lab[obs_atoms]]
                ph_rows.append(dict(chain_uid=r.chain_uid, pdb_id=r.pdb_id, mode=mode, frozen_mode=(mode == ph["mode"]),
                                    abs_err_sum=float(np.abs(e).sum()), err_sum=float(e.sum()),
                                    n_atoms=int(obs_atoms.sum()), true_sum=float(tsum[can2lab[obs_atoms]].sum())))
        for k in keys:
            if k not in strata:
                strata[k] = {t: Acc(v) for t, v in tasks.items()}
            for t in tasks:
                strata[k][t] += accs[t]
        g = str(r.pdb_id)
        if g not in per_group:
            per_group[g] = {t: Acc(v) for t, v in tasks.items()}
        for t in tasks:
            per_group[g][t] += accs[t]
    rows = []
    for k, d_ in strata.items():
        for t, a in d_.items():
            if a.n > 0:
                rows.append(dict(stratum=k, **a.report(t)))
    rep = pd.DataFrame(rows)
    # PDB-grouped bootstrap for AP and F1 of the main tasks
    groups = sorted(per_group)
    cis = []
    for t in tasks:
        st = {g: [per_group[g][t].pos, per_group[g][t].neg, per_group[g][t].cm] for g in groups}
        apb = M.grouped_bootstrap(groups, st, lambda acc: M.ap_from_histogram(acc[0], acc[1]), cfg["N_BOOTSTRAP"], cfg["SEED"])
        f1b = M.grouped_bootstrap(groups, st, lambda acc: M.from_confusion(*acc[2])["f1"], cfg["N_BOOTSTRAP"], cfg["SEED"])
        cis.append(dict(task=t, ap_ci95=M.ci(apb), f1_ci95=M.ci(f1b), n_pdb_groups=len(groups)))
    smd = pd.DataFrame(sm_rows)
    sm_sum = {}
    if len(smd):
        sm_sum = dict(pair_mae_all_observed_pairs=smd.pair_abs_err_sum.sum() / smd.pair_count.sum(),
                      atom_sum_mae=smd.atom_abs_err_sum.sum() / smd.n_atoms.sum(),
                      atom_sum_bias=smd.atom_err_sum.sum() / smd.n_atoms.sum(),
                      total_true_weight=smd.atom_true_sum.sum(), total_predicted_weight=smd.atom_pred_sum.sum())
    ph_sum = []
    phd = pd.DataFrame(ph_rows)
    if len(phd):
        for mode, g in phd.groupby("mode", sort=False):
            st = {k: [np.array([v.abs_err_sum.sum(), v.n_atoms.sum()])] for k, v in g.groupby("pdb_id")}
            b = M.grouped_bootstrap(sorted(st), st, lambda z: z[0][0] / max(z[0][1], 1), cfg["N_BOOTSTRAP"], cfg["SEED"])
            ph_sum.append(dict(mode=mode, frozen_on_S2=bool(g.frozen_mode.iloc[0]),
                               atom_smoothed_count_mae=g.abs_err_sum.sum() / g.n_atoms.sum(),
                               atom_smoothed_count_mae_ci95=M.ci(b),
                               atom_smoothed_count_bias=g.err_sum.sum() / g.n_atoms.sum(),
                               true_mean_count=g.true_sum.sum() / g.n_atoms.sum(), n_atoms=int(g.n_atoms.sum()),
                               n_chains=int(g.chain_uid.nunique()),
                               note="only the frozen mode is the S2-selected result; others are shown for transparency"))
    out = P(cfg, "s4_test_results")
    atomic_to_csv(pd.DataFrame(ph_sum), out / "s4_posthoc_rhpy1_smoothing_errors.csv")
    atomic_to_csv(rep, out / "s4_metrics_by_stratum.csv")
    atomic_to_csv(pd.DataFrame(cis), out / "s4_bootstrap_ci.csv")
    atomic_to_csv(pd.DataFrame(per_chain), out / "s4_per_chain_residue_metrics.csv")
    atomic_to_csv(smd, out / "s4_per_chain_expected_weight_errors.csv")
    atomic_to_csv(pd.DataFrame(exact_check), out / "s4_histogram_vs_exact_ap_check.csv")
    inter_counts = audit.drop_duplicates("pdb_id")[["interchain_pairs_inner", "interchain_pairs_transition"]].sum().to_dict() \
        if "interchain_pairs_inner" in audit else {}
    summary = dict(n_chains_evaluated=n_eval, n_chains_predicted=int(len(pred_ok)),
                   n_chains_with_structure_labels=len(ok_lab), mapping_status_counts=audit.status.value_counts().to_dict(),
                   expected_weight_summary=sm_sum, structural_interchain_contacts_not_predicted=inter_counts,
                   posthoc_rhpy1_smoothing=ph_sum,
                   note="Thresholds, calibration and models were frozen on S2 before this evaluation.")
    atomic_write_json(out / "s4_evaluation_summary.json", summary)
    log(f"S4 evaluation: {n_eval} chains evaluated")
    return rep, summary
