"""Sequence-based expected switching weights (Methods A-D).

At inference no distance is known, so the exported quantity is a PREDICTED
EXPECTATION  E[w(D) | sequence-derived features]  -- never a distance and never
the probability itself.  All targets below are computed from S2 TRAIN structures.

  A  E_w = p_in + p_tr * wbar,            wbar = E[w(D) | 4.55 < D <= 4.75] (S2 train)
  B  E_w = p_in + p_tr * w_hat(x),        w_hat = regression of w(D) on x, transition rows only
  C  E_w = P(res<=4.75|x) * g(x),         g = direct regression of w(D) (cross-entropy objective,
                                           targets in [0,1]) on atom pairs inside true residue
                                           contacts, then isotonic recalibration (S2 calib fold)
  D  E_w = P(res<=4.75|x) * (q_in + sum_k q_k * wbar_k),  q from a (2+K)-class model over
                                           outside / inner / K transition distance bins
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .models import fit_multiclass, fit_regressor
from .switching import switching_weight, transition_bin_of_distance


def method_a_fit(w, cls, weight):
    m = cls == 2
    if not m.any():
        return 0.5
    return float(np.average(w[m], weights=weight[m]))


def method_b_fit(F_tr, w_tr, weight_tr, params, seed, n_jobs, categorical):
    if len(w_tr) < 50:
        return None
    return fit_regressor(F_tr, w_tr, weight_tr, params, seed, n_jobs, objective="cross_entropy",
                         categorical=categorical)


def method_b_predict(model, F, fallback):
    if model is None:
        return np.full(len(F), fallback)
    return np.clip(model.predict(F), 0.0, 1.0)


class MethodC:
    def __init__(self, model, iso=None):
        self.model, self.iso = model, iso

    def predict_conditional(self, F, calibrated=True):
        g = np.clip(self.model.predict(F), 0.0, 1.0)
        if calibrated and self.iso is not None:
            g = self.iso.predict(g)
        return np.clip(g, 0.0, 1.0)


def method_c_fit(F, w, weight, params, seed, n_jobs, categorical, F_cal=None, w_cal=None, weight_cal=None,
                 es_rounds=50):
    m = fit_regressor(F, w, weight, params, seed, n_jobs, objective="cross_entropy",
                      Xv=F_cal, yv=w_cal, wv=weight_cal, es_rounds=es_rounds, categorical=categorical)
    obj = MethodC(m)
    if F_cal is not None and len(w_cal) > 20:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.clip(m.predict(F_cal), 0, 1), w_cal, sample_weight=weight_cal)
        obj.iso = iso
    return obj


class MethodD:
    def __init__(self, model, bin_weights, n_bins):
        self.model, self.bin_weights, self.n_bins = model, np.asarray(bin_weights), n_bins

    def predict_conditional(self, F):
        p = self.model.predict_proba(F)
        # classes: 0 outside, 1 inner, 2..K+1 transition bins
        e = p[:, 1] + p[:, 2:2 + self.n_bins] @ self.bin_weights[: p.shape[1] - 2]
        return np.clip(e, 0.0, 1.0), p


def method_d_fit(F, d, cls, weight, n_bins, params, seed, n_jobs, categorical, F_cal=None, d_cal=None,
                 cls_cal=None, weight_cal=None, es_rounds=50, switch_kind="charmm_cubic"):
    def labels(dd, cc):
        b = transition_bin_of_distance(np.nan_to_num(dd, nan=99.0), n_bins)
        y = np.where(cc == 1, 1, np.where(cc == 2, 2 + np.maximum(b, 0), 0))
        return y.astype(int)
    y = labels(d, cls)
    bw = []
    for k in range(n_bins):
        m = (y == 2 + k)
        bw.append(float(np.average(switching_weight(d[m], kind=switch_kind), weights=weight[m])) if m.any()
                  else float(1 - (k + 0.5) / n_bins))
    kw = {}
    if F_cal is not None:
        yv = labels(d_cal, cls_cal)
        present = set(np.unique(y))
        okv = np.isin(yv, list(present))
        kw = dict(Xv=F_cal[okv], yv=yv[okv], wv=weight_cal[okv], es_rounds=es_rounds)
    m = fit_multiclass(F, y, weight, params, seed, n_jobs, categorical=categorical, **kw)
    # map model classes to full class list (some bins may be absent)
    return MethodDWrapped(m, bw, n_bins)


class MethodDWrapped(MethodD):
    def predict_conditional(self, F):
        p_raw = self.model.predict_proba(F)
        classes = list(self.model.classes_)
        p = np.zeros((len(F), 2 + self.n_bins))
        for ci, c in enumerate(classes):
            p[:, int(c)] = p_raw[:, ci]
        e = p[:, 1] + p[:, 2:] @ self.bin_weights
        return np.clip(e, 0.0, 1.0), p
