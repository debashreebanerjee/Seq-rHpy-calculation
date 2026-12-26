"""Evaluation metrics at natural prevalence, with optional sample weights.

Weighted rows are used to represent blocks of pairs that all receive the same
score (e.g. 'n atom pairs outside the candidate filter, score 0, label 0') so
that full-population metrics are EXACT without materialising every pair.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-12
# Fine score bins for mergeable histograms (bootstrap, very large test sets).
HIST_EDGES = np.concatenate([[0.0], 1.0 / (1.0 + np.exp(-np.linspace(-14, 14, 4095))), [1.0 + 1e-9]])


def _w(w, n):
    return np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)


def best_f1_threshold(y, s, w=None):
    """Exact F1-optimal threshold (predict positive if s >= t), weighted."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    w = _w(w, len(y))
    if y.sum() == 0:
        return 0.5, 0.0
    o = np.argsort(-s, kind="stable")
    s_o, y_o, w_o = s[o], y[o], w[o]
    tp = np.cumsum(w_o * y_o)
    fp = np.cumsum(w_o * ~y_o)
    last = np.r_[np.flatnonzero(np.diff(s_o) != 0), len(s_o) - 1]   # end of each tie block
    tp, fp, thr = tp[last], fp[last], s_o[last]
    P = (w * y).sum()
    prec = tp / np.maximum(tp + fp, EPS)
    rec = tp / max(P, EPS)
    f1 = 2 * prec * rec / np.maximum(prec + rec, EPS)
    k = int(np.argmax(f1))
    return float(thr[k]), float(f1[k])


def confusion(y, s, t, w=None):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(s) >= t
    w = _w(w, len(y))
    tp = float((w * (y & pred)).sum())
    fp = float((w * (~y & pred)).sum())
    fn = float((w * (y & ~pred)).sum())
    tn = float((w * (~y & ~pred)).sum())
    return tp, fp, fn, tn


def from_confusion(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return dict(precision=prec, recall=rec, f1=f1, mcc=float(mcc), tp=tp, fp=fp, fn=fn, tn=tn)


def ece(y, s, w=None, n_bins=15):
    """Expected calibration error with equal-mass (weighted quantile) bins."""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    w = _w(w, len(y))
    if len(y) == 0:
        return float("nan"), []
    o = np.argsort(s)
    cw = np.cumsum(w[o]) / w.sum()
    bins = np.minimum((cw * n_bins).astype(int), n_bins - 1)
    out, rows = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if not m.any():
            continue
        ww = w[o][m]
        ps, ys = (ww * s[o][m]).sum() / ww.sum(), (ww * y[o][m]).sum() / ww.sum()
        out += ww.sum() / w.sum() * abs(ps - ys)
        rows.append(dict(bin=b, mean_predicted=float(ps), observed_frequency=float(ys), weight=float(ww.sum())))
    return float(out), rows


def binary_report(y, s, w=None, threshold=None, name=""):
    """Full binary metric set at natural prevalence (weights reconstruct it)."""
    y = np.asarray(y).astype(int)
    s = np.clip(np.asarray(s, dtype=np.float64), 0, 1)
    w = _w(w, len(y))
    rep = dict(task=name, n_rows=int(len(y)), weighted_n=float(w.sum()),
               positives=float((w * y).sum()), prevalence=float((w * y).sum() / max(w.sum(), EPS)))
    if rep["positives"] == 0 or rep["positives"] == rep["weighted_n"]:
        rep.update(average_precision=float("nan"), roc_auc=float("nan"))
    else:
        rep["average_precision"] = float(average_precision_score(y, s, sample_weight=w))
        rep["roc_auc"] = float(roc_auc_score(y, s, sample_weight=w))
    t_opt, f_opt = best_f1_threshold(y, s, w)
    t = t_opt if threshold is None else threshold
    rep["threshold"] = float(t)
    rep["threshold_source"] = "F1-optimal on this data" if threshold is None else "frozen (S2 validation)"
    rep.update(from_confusion(*confusion(y, s, t, w)))
    rep["brier"] = float((w * (s - y) ** 2).sum() / w.sum())
    sc = np.clip(s, 1e-7, 1 - 1e-7)
    rep["log_loss"] = float(-(w * (y * np.log(sc) + (1 - y) * np.log(1 - sc))).sum() / w.sum())
    rep["ece"], _ = ece(y, s, w)
    return rep


def score_histogram(y, s, w=None):
    """Mergeable (pos, neg) histograms over HIST_EDGES."""
    y = np.asarray(y).astype(bool)
    s = np.clip(np.asarray(s, dtype=np.float64), 0, 1)
    w = _w(w, len(y))
    b = np.clip(np.searchsorted(HIST_EDGES, s, side="right") - 1, 0, len(HIST_EDGES) - 2)
    nb = len(HIST_EDGES) - 1
    return (np.bincount(b[y], weights=w[y], minlength=nb), np.bincount(b[~y], weights=w[~y], minlength=nb))


def ap_from_histogram(pos, neg):
    """AP from histograms (ties within a bin are treated as one threshold)."""
    pos = np.asarray(pos, dtype=np.float64)[::-1]
    neg = np.asarray(neg, dtype=np.float64)[::-1]
    P = pos.sum()
    if P <= 0:
        return float("nan")
    tp = np.cumsum(pos)
    fp = np.cumsum(neg)
    prec = tp / np.maximum(tp + fp, EPS)
    return float(np.sum(pos / P * prec))


def roc_auc_from_histogram(pos, neg):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    cneg = np.cumsum(neg) - neg  # negatives strictly below
    return float(((pos * (cneg + 0.5 * neg)).sum()) / (P * N))


def grouped_bootstrap(group_ids, per_group_stats, stat_fn, n_boot=200, seed=0):
    """Bootstrap by resampling GROUPS (PDB IDs) with replacement.

    per_group_stats: dict group -> additive statistics (numpy arrays/tuples);
    stat_fn(summed_stats) -> scalar (or dict).  Returns list of bootstrap values.
    """
    rng = np.random.default_rng(seed)
    groups = list(dict.fromkeys(group_ids))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        acc = None
        for g in pick:
            st = per_group_stats[groups[g]]
            acc = [np.array(x, dtype=np.float64, copy=True) for x in st] if acc is None else \
                [a + np.asarray(x) for a, x in zip(acc, st)]
        vals.append(stat_fn(acc))
    return vals


def ci(vals, alpha=0.05):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def regression_report(y_true, y_pred, w=None, name=""):
    from scipy.stats import pearsonr, spearmanr
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    w = _w(w, len(y_true))
    err = y_pred - y_true
    rep = dict(task=name, n_rows=int(len(y_true)), weighted_n=float(w.sum()),
               mae=float((w * np.abs(err)).sum() / w.sum()),
               rmse=float(np.sqrt((w * err ** 2).sum() / w.sum())),
               bias=float((w * err).sum() / w.sum()))
    if len(y_true) > 2 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        rep["pearson_unweighted_rows"] = float(pearsonr(y_true, y_pred)[0])
        rep["spearman_unweighted_rows"] = float(spearmanr(y_true, y_pred)[0])
    return rep


def expected_weight_calibration(e_pred, w_true, weight=None, n_bins=10):
    """Reliability of expected weights: within bins of predicted E[w], mean true w."""
    _, rows = ece(w_true, e_pred, weight, n_bins)
    return rows


SEPARATION_STRATA = ((1, 1), (2, 5), (6, 11), (12, 23), (24, 10 ** 9))


def separation_stratum(sep):
    sep = np.asarray(sep)
    out = np.full(len(sep), "", dtype="U8")
    for lo, hi in SEPARATION_STRATA:
        out[(sep >= lo) & (sep <= hi)] = f"{lo}-{hi}" if hi < 10 ** 9 else f">={lo}"
    return out
