"""Training / calibration sample construction (S2 only).

Coordinates are read ONLY through the label arrays produced by labels.py, to
define targets.  Every sampled row carries its inclusion probability pi so that
weights 1/pi reconstruct the NATURAL (unsampled) distribution; class balancing is
then an explicit, documented re-weighting choice rather than a hidden side effect.
"""
from __future__ import annotations

import numpy as np

from .atomfeat import RESATOM_INDEX, enumerate_atom_pairs_for_residue_pairs
from .labels import residue_pair_classes
from .switching import switching_weight


def label_atom_index(lab):
    L = int(lab["L"])
    seq = str(lab["sequence"])
    s_idx = lab["atom_seq_idx"].astype(np.int64)
    count = np.bincount(s_idx, minlength=L).astype(np.int64) if len(s_idx) else np.zeros(L, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    ra = np.array([RESATOM_INDEX[(seq[r], a)] for r, a in zip(s_idx, lab["atom_name"])], dtype=np.int16)
    return start, count, ra


def all_residue_pairs(lab):
    L = int(lab["L"])
    pi, pj = np.triu_indices(L, k=1)
    obs = lab["observed_res"]
    known = obs[pi] & obs[pj]
    cls, mind = residue_pair_classes(pi, pj, L, lab["res_keys"], lab["res_min_d"])
    return pi.astype(np.int32), pj.astype(np.int32), cls, mind, known


def atom_pair_distance_lookup(lab, a, b):
    """Distance for observed atom pairs (a<b in label atom indexing, a in lower residue);
    NaN where d > 4.75 (not stored) -> class outside."""
    n = len(lab["atom_seq_idx"])
    keys = lab["pair_i"].astype(np.int64) * n + lab["pair_j"].astype(np.int64)
    q = np.asarray(a, dtype=np.int64) * n + np.asarray(b, dtype=np.int64)
    pos = np.searchsorted(keys, q)
    pos_c = np.clip(pos, 0, max(len(keys) - 1, 0))
    d = np.full(len(q), np.nan, dtype=np.float32)
    if len(keys):
        hit = keys[pos_c] == q
        d[hit] = lab["pair_d"][pos_c[hit]]
    return d


def classes_from_distance(d, r_in=4.55, r_out=4.75):
    d = np.asarray(d, dtype=np.float64)
    cls = np.zeros(len(d), dtype=np.int8)
    ok = np.isfinite(d)
    cls[ok & (d <= r_in)] = 1
    cls[ok & (d > r_in) & (d <= r_out)] = 2
    return cls


def sample_baseline_a(y25, rng, per_chain_quota, neg_to_pos, remaining):
    """Verbatim re-implementation of the original notebook's per-chain sampler
    (cell 11), except that the RNG is per chain (resumable) instead of global."""
    quota = min(per_chain_quota, len(y25), remaining)
    if quota <= 0:
        return np.empty(0, dtype=np.int64)
    pos = np.flatnonzero(y25 == 1)
    neg = np.flatnonzero(y25 == 0)
    pos_take = min(len(pos), max(1, quota // (neg_to_pos + 1))) if len(pos) else 0
    neg_take = min(len(neg), quota - pos_take)
    if pos_take + neg_take < quota:
        pos_take += max(0, min(len(pos) - pos_take, quota - pos_take - neg_take))
    pos_sel = rng.choice(pos, size=pos_take, replace=False) if pos_take else np.array([], dtype=np.int64)
    neg_sel = rng.choice(neg, size=neg_take, replace=False) if neg_take else np.array([], dtype=np.int64)
    sel = np.concatenate([pos_sel, neg_sel]).astype(np.int64)
    rng.shuffle(sel)
    return sel


def stratified_sample(cls, known, rng, inner_cap, trans_cap, outside_n):
    """Stratified residue-pair sample with inclusion probabilities."""
    idx_all, pi_all = [], []
    for c, n_take in ((1, inner_cap), (2, trans_cap), (0, outside_n)):
        pool = np.flatnonzero(known & (cls == c))
        k = int(min(len(pool), n_take))
        if k == 0:
            continue
        sel = rng.choice(pool, size=k, replace=False)
        idx_all.append(sel)
        pi_all.append(np.full(k, k / len(pool)))
    if not idx_all:
        return np.empty(0, np.int64), np.empty(0, np.float64)
    idx = np.concatenate(idx_all)
    pi = np.concatenate(pi_all)
    o = np.argsort(idx)
    return idx[o].astype(np.int64), pi[o]


def atom_conditional_rows(lab, ri, rj, rng, outside_keep, atom_index=None, switch_kind="charmm_cubic"):
    """Atom pairs inside the given residue pairs (true residue contacts) with labels.
    Keeps all inner/transition atom pairs, outside ones with probability outside_keep."""
    start, count, ra = atom_index if atom_index is not None else label_atom_index(lab)
    k, a, b = enumerate_atom_pairs_for_residue_pairs(ri, rj, start, count)
    if len(k) == 0:
        return None
    d = atom_pair_distance_lookup(lab, a, b)
    cls = classes_from_distance(d)
    keep = (cls > 0) | (rng.random(len(cls)) < outside_keep)
    pi_a = np.where(cls > 0, 1.0, outside_keep)
    k, a, b, d, cls, pi_a = k[keep], a[keep], b[keep], d[keep], cls[keep], pi_a[keep]
    w = np.where(np.isfinite(d), switching_weight(np.nan_to_num(d, nan=99.0), kind=switch_kind), 0.0)
    return dict(res_row=k.astype(np.int32), ra_i=ra[a], ra_j=ra[b], cls=cls, d=d.astype(np.float32),
                w=w.astype(np.float32), pi_atom=pi_a.astype(np.float32))


def unconditional_792_rows(lab, rng, n_pos, neg_to_pos, atom_index=None, max_tries=50):
    """Re-creation of the expanded pipeline's sampling (positives <=4.55 vs UNIFORM
    negatives over all inter-residue atom pairs) with inclusion probabilities."""
    start, count, ra = atom_index if atom_index is not None else label_atom_index(lab)
    n_atoms = len(ra)
    if n_atoms < 2:
        return None
    seq_idx = lab["atom_seq_idx"].astype(np.int64)
    d = lab["pair_d"]
    pos_mask = d <= 4.55
    P_i = lab["pair_i"][pos_mask].astype(np.int64)
    P_j = lab["pair_j"][pos_mask].astype(np.int64)
    n_pos_total = len(P_i)
    from .chemistry import n_inter_residue_atom_pairs
    eligible = n_inter_residue_atom_pairs(count)
    n_neg_total = eligible - n_pos_total
    if n_pos_total == 0 or n_neg_total <= 0:
        return None
    kp = int(min(n_pos, n_pos_total))
    sel = rng.choice(n_pos_total, size=kp, replace=False)
    pa, pb = P_i[sel], P_j[sel]
    pos_keys = set((P_i * n_atoms + P_j).tolist())
    want = int(min(kp * neg_to_pos, n_neg_total))
    chosen, na, nb = set(), [], []
    for _ in range(max_tries):
        if len(na) >= want:
            break
        x = rng.integers(0, n_atoms, size=max(4 * want, 256))
        y = rng.integers(0, n_atoms, size=max(4 * want, 256))
        lo, hi = np.minimum(x, y), np.maximum(x, y)
        ok = seq_idx[lo] != seq_idx[hi]
        for u, v in zip(lo[ok], hi[ok]):
            key = int(u) * n_atoms + int(v)
            if key in pos_keys or key in chosen:
                continue
            chosen.add(key)
            na.append(u)
            nb.append(v)
            if len(na) >= want:
                break
    a = np.concatenate([pa, np.asarray(na, dtype=np.int64)])
    b = np.concatenate([pb, np.asarray(nb, dtype=np.int64)])
    # orient by residue (label pairs already satisfy residue(a) < residue(b))
    swap = seq_idx[a] > seq_idx[b]
    a[swap], b[swap] = b[swap].copy(), a[swap].copy()
    y = np.concatenate([np.ones(kp, np.int8), np.zeros(len(na), np.int8)])
    pi = np.concatenate([np.full(kp, kp / n_pos_total), np.full(len(na), len(na) / n_neg_total)])
    return dict(ri=seq_idx[a].astype(np.int32), rj=seq_idx[b].astype(np.int32), ra_i=ra[a], ra_j=ra[b],
                y25=y, pi=pi.astype(np.float32))


def build_chain_samples(lab, maps, extractor, cfg, role, rng, a_quota=0, a_remaining=0, do_792u=False):
    """All samples for one S2 training-side chain.  role in {'fit', 'calib'}."""
    out = {}
    pi_r, pj_r, cls, mind, known = all_residue_pairs(lab)
    sep = (pj_r - pi_r).astype(np.int32)
    atom_index = label_atom_index(lab)

    def feats(idx):
        return extractor.gather(maps, pi_r[idx], pj_r[idx])

    if role == "fit":
        y25 = (cls == 1).astype(np.int8)
        y25_known = np.where(known, y25, 0)
        selA = sample_baseline_a(y25_known[known] if not known.all() else y25, rng, a_quota,
                                 cfg["A_NEG_TO_POS"], a_remaining)
        if not known.all():
            selA = np.flatnonzero(known)[selA]
        if len(selA):
            out["A_X"] = feats(selA).astype(np.float32)
            out["A_cls"] = cls[selA]
            out["A_sep"] = sep[selA]
        budget = cfg.get("_MAIN_PER_CHAIN_BUDGET", 10 ** 9)
        n_pos_avail = int(min(cfg["MAIN_INNER_CAP"], (known & (cls == 1)).sum()) +
                          min(cfg["MAIN_TRANSITION_CAP"], (known & (cls == 2)).sum()))
        out_n = int(max(20, cfg["MAIN_OUTSIDE_PER_POSITIVE"] * n_pos_avail))
        scale = min(1.0, budget / max(1, n_pos_avail + out_n))
        idx, pi = stratified_sample(cls, known, rng, int(cfg["MAIN_INNER_CAP"] * scale) or 1,
                                    int(cfg["MAIN_TRANSITION_CAP"] * scale) or 1, int(out_n * scale) or 1)
        prefix = "M"
    else:
        n_pos = int(min(cfg["MAIN_INNER_CAP"], (known & (cls == 1)).sum()) +
                    min(cfg["MAIN_TRANSITION_CAP"], (known & (cls == 2)).sum()))
        idx, pi = stratified_sample(cls, known, rng, cfg["MAIN_INNER_CAP"], cfg["MAIN_TRANSITION_CAP"],
                                    max(cfg["CALIB_NATURAL_PER_CHAIN"], n_pos))
        prefix = "K"
    if len(idx):
        out[f"{prefix}_X"] = feats(idx).astype(np.float16)
        out[f"{prefix}_cls"] = cls[idx]
        out[f"{prefix}_sep"] = sep[idx]
        out[f"{prefix}_pi"] = pi.astype(np.float32)

    # ---- atom-conditional sample (true residue contacts at <= 4.75 A) ----
    pool = np.flatnonzero(known & (cls >= 1))
    k = int(min(len(pool), cfg["ATOM_RESPAIRS_PER_CHAIN"]))
    if k:
        rsel = np.sort(rng.choice(pool, size=k, replace=False))
        rows = atom_conditional_rows(lab, pi_r[rsel], pj_r[rsel], rng, cfg["ATOM_OUTSIDE_KEEP"], atom_index,
                                     cfg["SWITCH_FUNCTION"])
        if rows is not None and len(rows["cls"]):
            p = "AC" if role == "fit" else "AK"
            out[f"{p}_resX"] = feats(rsel).astype(np.float16)
            out[f"{p}_res_sep"] = sep[rsel]
            out[f"{p}_res_pi"] = np.full(k, k / len(pool), dtype=np.float32)
            out[f"{p}_res_cls"] = cls[rsel]
            for kk, v in rows.items():
                out[f"{p}_{kk}"] = v

    # ---- unconditional 792-feature comparator sample ----
    if do_792u:
        u = unconditional_792_rows(lab, rng, cfg["U792_POS_PER_CHAIN"], cfg["U792_NEG_TO_POS"], atom_index)
        if u is not None and len(u["y25"]):
            p = "U" if role == "fit" else "UK"
            out[f"{p}_X"] = extractor.gather(maps, u["ri"], u["rj"]).astype(np.float16)
            for kk in ("ra_i", "ra_j", "y25", "pi"):
                out[f"{p}_{kk}"] = u[kk]
            out[f"{p}_sep"] = (u["rj"] - u["ri"]).astype(np.int32)
    return out
