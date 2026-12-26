"""Model wrappers: residue-level cumulative models, conditional atom models,
calibration, PCA.  All probabilities returned are finite and in [0, 1];
cumulative outputs satisfy P(d<=4.55) <= P(d<=4.75) (enforced and audited).
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

EPS = 1e-7


def class_weights(y, base_w, scheme: str):
    """Combine natural weights (1/pi) with a class-balancing scheme."""
    y = np.asarray(y)
    w = np.asarray(base_w, dtype=np.float64).copy()
    if scheme == "natural":
        return w
    classes = np.unique(y)
    tot = w.sum()
    out = w.copy()
    for c in classes:
        m = y == c
        wc = w[m].sum()
        if wc <= 0:
            continue
        factor = tot / (len(classes) * wc)
        if scheme == "sqrt_balanced":
            factor = np.sqrt(factor)
        elif scheme != "balanced":
            raise ValueError(scheme)
        out[m] = w[m] * factor
    return out * (len(y) / out.sum())


def _lgbm_classifier(params, seed, n_jobs, **extra):
    from lightgbm import LGBMClassifier
    p = dict(params)
    p.update(extra)
    p.setdefault("verbosity", -1)
    return LGBMClassifier(random_state=seed, n_jobs=n_jobs, deterministic=True, force_row_wise=True, **p)


def fit_binary(X, y, w, params, seed, n_jobs, Xv=None, yv=None, wv=None, es_rounds=50, categorical="auto",
               spw=None):
    import lightgbm as lgb
    extra = {}
    if spw is not None:
        extra["scale_pos_weight"] = spw
    m = _lgbm_classifier(params, seed, n_jobs, **extra)
    kw = {}
    if Xv is not None:
        kw = dict(eval_set=[(Xv, yv)], eval_sample_weight=[wv], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(es_rounds, verbose=False)])
    m.fit(X, y, sample_weight=w, categorical_feature=categorical, **kw)
    return m


def fit_multiclass(X, y, w, params, seed, n_jobs, Xv=None, yv=None, wv=None, es_rounds=50, categorical="auto"):
    import lightgbm as lgb
    m = _lgbm_classifier(params, seed, n_jobs, objective="multiclass")
    kw = {}
    if Xv is not None:
        kw = dict(eval_set=[(Xv, yv)], eval_sample_weight=[wv], eval_metric="multi_logloss",
                  callbacks=[lgb.early_stopping(es_rounds, verbose=False)])
    m.fit(X, y, sample_weight=w, categorical_feature=categorical, **kw)
    return m


def fit_regressor(X, y, w, params, seed, n_jobs, objective="cross_entropy", Xv=None, yv=None, wv=None,
                  es_rounds=50, categorical="auto"):
    import lightgbm as lgb
    from lightgbm import LGBMRegressor
    p = dict(params)
    p.setdefault("verbosity", -1)
    m = LGBMRegressor(objective=objective, random_state=seed, n_jobs=n_jobs, deterministic=True,
                      force_row_wise=True, **p)
    kw = {}
    if Xv is not None:
        kw = dict(eval_set=[(Xv, yv)], eval_sample_weight=[wv],
                  callbacks=[lgb.early_stopping(es_rounds, verbose=False)])
    m.fit(X, y, sample_weight=w, categorical_feature=categorical, **kw)
    return m


class CumulativeCalibrator:
    """Isotonic calibration of the two cumulative probabilities on held-out S2
    data with natural weights; coherence c25 <= c45 is enforced afterwards."""

    def __init__(self):
        self.iso25 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.iso45 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.stats = {}

    def fit(self, c25, c45, cls, w):
        cls = np.asarray(cls)
        self.iso25.fit(c25, (cls == 1).astype(float), sample_weight=w)
        self.iso45.fit(c45, (cls >= 1).astype(float), sample_weight=w)
        a, b = self.transform(c25, c45, record=False)
        return self

    def transform(self, c25, c45, record=True):
        a = self.iso25.predict(np.asarray(c25, dtype=np.float64))
        b = self.iso45.predict(np.asarray(c45, dtype=np.float64))
        viol = b < a
        if record:
            self.stats["last_violation_fraction"] = float(viol.mean()) if len(a) else 0.0
        b = np.maximum(a, b)
        return np.clip(a, 0, 1), np.clip(b, 0, 1)


def coherent(c25, c45):
    c25 = np.clip(np.asarray(c25, dtype=np.float64), 0, 1)
    c45 = np.clip(np.asarray(c45, dtype=np.float64), 0, 1)
    viol = float((c45 < c25).mean()) if len(c25) else 0.0
    return c25, np.maximum(c25, c45), viol


class ResidueCumModel:
    """Residue-pair model returning (P(d<=4.55), P(d<=4.75)).  kind:
    'binary_pair' (two binary LightGBMs) or 'multiclass' (classes 0 out/1 inner/2 trans)."""

    def __init__(self, name, kind, m25=None, m45=None, multi=None, description="", n_features=660):
        self.name, self.kind, self.m25, self.m45, self.multi = name, kind, m25, m45, multi
        self.calibrator = None
        self.description = description
        self.n_features = n_features
        self.raw_violation_fraction = None

    def raw(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.shape[1] != self.n_features:
            raise ValueError(f"{self.name}: expected {self.n_features} features, got {X.shape[1]}")
        if self.kind == "multiclass":
            p = self.multi.predict_proba(X)
            return np.clip(p[:, 1], 0, 1), np.clip(p[:, 1] + p[:, 2], 0, 1)
        c25 = self.m25.predict_proba(X)[:, 1]
        c45 = self.m45.predict_proba(X)[:, 1]
        a, b, v = coherent(c25, c45)
        self.raw_violation_fraction = v
        return a, b

    def calibrated(self, X):
        a, b = self.raw(X)
        if self.calibrator is None:
            return a, b
        return self.calibrator.transform(a, b)


class AtomCondModel:
    """Conditional atom-pair model: q = P(atom class | residue pair has min d <= 4.75, x).
    kind 'multiclass' or 'binary_pair'.  layout in {'D1','D2','D792'}."""

    def __init__(self, name, layout, kind, multi=None, m25=None, m45=None, pca=None, n_pca=0):
        self.name, self.layout, self.kind = name, layout, kind
        self.multi, self.m25, self.m45, self.pca, self.n_pca = multi, m25, m45, pca, n_pca
        self.calibrator = None

    def features(self, ra_i, ra_j, sep, esm_rows=None, pcs_rows=None):
        from .atomfeat import d1_features, d792_features
        if self.layout == "D1":
            return d1_features(ra_i, ra_j, sep)
        if self.layout == "D2":
            return np.hstack([d1_features(ra_i, ra_j, sep), np.asarray(pcs_rows, dtype=np.float32)])
        if self.layout == "D792":
            return d792_features(esm_rows, ra_i, ra_j)
        raise ValueError(self.layout)

    def raw(self, F):
        if self.kind == "multiclass":
            p = self.multi.predict_proba(F)
            return np.clip(p[:, 1], 0, 1), np.clip(p[:, 1] + p[:, 2], 0, 1)
        a, b, _ = coherent(self.m25.predict_proba(F)[:, 1], self.m45.predict_proba(F)[:, 1])
        return a, b

    def conditional(self, F, calibrated=True):
        a, b = self.raw(F)
        if calibrated and self.calibrator is not None:
            return self.calibrator.transform(a, b)
        return a, b


def combine_hierarchical(c45_res, q25, q45):
    """P(d_atom<=4.55|x) = P(res<=4.75|x) * q25,  P(d_atom<=4.75|x) = P(res<=4.75|x) * q45.
    Returns p_inner, p_transition, p_outside (each in [0,1], summing to 1)."""
    c = np.clip(np.asarray(c45_res, dtype=np.float64), 0, 1)
    p25 = c * np.clip(q25, 0, 1)
    p45 = np.maximum(p25, c * np.clip(q45, 0, 1))
    p_in = p25
    p_tr = np.clip(p45 - p25, 0, 1)
    p_out = np.clip(1.0 - p45, 0, 1)
    return p_in, p_tr, p_out


def fit_pca(X, k, seed):
    from sklearn.decomposition import PCA
    return PCA(n_components=k, random_state=seed, svd_solver="randomized").fit(np.asarray(X, dtype=np.float32))


def candidate_threshold(c45, cls, w, recall_target):
    """Largest threshold t such that weighted recall of true residue contacts
    (min d <= 4.75) among pairs with c45 >= t is >= recall_target."""
    c45 = np.asarray(c45, dtype=np.float64)
    pos = np.asarray(cls) >= 1
    w = np.asarray(w, dtype=np.float64)
    s = c45[pos]
    ws = w[pos]
    if len(s) == 0:
        return 0.0
    o = np.argsort(-s)
    cum = np.cumsum(ws[o]) / ws.sum()
    k = int(np.searchsorted(cum, recall_target))
    k = min(k, len(s) - 1)
    return float(s[o][k])


def assign_regions(p_in, p_tr, t_in, t_tr):
    region = np.full(len(p_in), 0, dtype=np.int8)
    inner = p_in >= t_in
    region[inner] = 1
    region[(~inner) & (p_tr >= t_tr) & (p_tr > 0)] = 2
    return region
