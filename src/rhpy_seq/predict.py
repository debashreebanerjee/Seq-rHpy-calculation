"""SEQUENCE-ONLY inference.  This module must never import labels.py / datasets.py or
read any structure file: inputs are a sequence, a chain identifier, the ESM feature
extractor and the frozen model bundle (checked by sanity.check_inference_isolation).

Per chain it writes
  s4_test_results/predictions/<chain>.npz      residue-pair probabilities for EVERY i<j pair
                                               (NaN for pairs no ESM window covers)
  s4_neighbourlists/chains/<chain>.parquet     every retained atom pair (P(d<=4.75) >= STORE_MIN_PROB)
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from . import atomfeat
from .atomfeat import enumerate_atom_pairs_for_residue_pairs, intra_residue_atom_pairs
from .chemistry import build_chain_atom_table, is_canonical_sequence
from .config import P
from .io_utils import atomic_savez, atomic_to_parquet, load_npz_checked, safe_name, sha256_file, signature_of
from .models import assign_regions, combine_hierarchical
from .smoothing import method_b_predict

SCOPE_INTER, SCOPE_INTRA = 0, 1


def load_bundle(path):
    B = joblib.load(path)
    if B.get("s4_used_for_any_decision") is not False:
        raise RuntimeError("Bundle does not certify that S4 was unused for selection")
    B["sha256"] = sha256_file(path)
    lut = {}
    pr = B["intra_prior"]
    for a, b, pi, pt, mw in zip(pr.ra_i, pr.ra_j, pr.p_inner, pr.p_transition, pr.mean_weight):
        lut[(int(a), int(b))] = (float(pi), float(pt), float(mw))
    B["_intra_lut"] = lut
    return B


def tri_index(pi, pj, L):
    pi = np.asarray(pi, dtype=np.int64)
    pj = np.asarray(pj, dtype=np.int64)
    return pi * L - pi * (pi + 1) // 2 + (pj - pi - 1)


def _expected_weight(B, p_in, p_tr, c45, F2):
    S = B["smoothing_method"]
    sm = B["smoothing"]
    if S == "A":
        return np.clip(p_in + p_tr * sm["wbar"], 0, 1)
    if S == "B":
        return np.clip(p_in + p_tr * method_b_predict(sm["B"], F2, sm["wbar"]), 0, 1)
    if S == "C":
        return np.clip(c45 * sm["C"].predict_conditional(F2, calibrated=True), 0, 1)
    return np.clip(c45 * sm["D"].predict_conditional(F2)[0], 0, 1)


def predict_chain(sequence, extractor, B, cfg):
    """Returns (residue_arrays: dict, atom_pairs: DataFrame, meta: dict).  No structure input."""
    t0 = time.time()
    L = len(sequence)
    th = B["thresholds"]
    tau = th["candidate_tau"]
    meta = dict(length=L, canonical=is_canonical_sequence(sequence), warnings=[])
    tab = build_chain_atom_table(sequence)
    n_atoms = len(tab["res_idx"])
    meta["n_atoms"] = n_atoms
    if len(tab["noncanonical_positions"]):
        meta["warnings"].append(f"{len(tab['noncanonical_positions'])} non-canonical residues: no atoms generated")
    n_pairs = L * (L - 1) // 2
    c25 = np.full(n_pairs, np.nan, dtype=np.float32)
    c45 = np.full(n_pairs, np.nan, dtype=np.float32)
    a25 = np.full(n_pairs, np.nan, dtype=np.float32)
    a25raw = np.full(n_pairs, np.nan, dtype=np.float32)
    cand_i, cand_j, cand_X = [], [], []
    coverage = dict(pairs_total=n_pairs, pairs_covered=0, pairs_uncovered=n_pairs, windowed=False, windows=[])
    if L >= 2:
        for item in extractor.iter_all_pairs(sequence, cfg["PAIR_CHUNK"]):
            if "coverage" in item:
                coverage = item["coverage"]
                continue
            X = item["X"]
            idx = tri_index(item["pi"], item["pj"], L)
            r25, r45 = B["residue_model"].calibrated(X)
            c25[idx], c45[idx] = r25, r45
            ar25, ar45 = B["baseline_A"].raw(X)
            a25raw[idx] = ar25
            a25[idx] = B["baseline_A"].calibrator.transform(ar25, ar45)[0]
            sel = r45 >= tau
            if sel.any():
                cand_i.append(item["pi"][sel]); cand_j.append(item["pj"][sel]); cand_X.append(X[sel])
    if coverage.get("windowed"):
        meta["warnings"].append(f"L={L} > ESM limit: {len(coverage['windows'])} windows; "
                                f"{coverage['pairs_uncovered']} residue pairs uncovered (no prediction)")
    res = dict(c25=c25.astype(np.float16), c45=c45.astype(np.float16), baselineA_c25=a25.astype(np.float16),
               baselineA_raw25=a25raw.astype(np.float16), L=np.int32(L))
    ci = np.concatenate(cand_i) if cand_i else np.empty(0, np.int32)
    cj = np.concatenate(cand_j) if cand_j else np.empty(0, np.int32)
    CX = np.concatenate(cand_X) if cand_X else np.empty((0, extractor.n_features), np.float32)
    meta.update(coverage={k: v for k, v in coverage.items() if k != "windows"}, n_candidate_residue_pairs=int(len(ci)))
    ra = atomfeat.resatom_codes_for_sequence(sequence, tab) if n_atoms else np.empty(0, np.int16)
    frames = []
    scored = stored = 0
    ew_dropped = 0.0
    pca = B["pca"]
    if len(ci) and n_atoms:
        pcs = pca.transform(CX)
        k, a, b = enumerate_atom_pairs_for_residue_pairs(ci, cj, tab["res_atom_start"], tab["res_atom_count"])
        am0 = B["atom_model"]
        chunk = atomfeat.atom_chunk_rows(792 if (am0 is not None and am0.layout == "D792") else 64)
        for s in range(0, len(k), chunk):
            e = min(len(k), s + chunk)
            kk, aa, bb = k[s:e], a[s:e], b[s:e]
            sep = (cj[kk] - ci[kk]).astype(np.int64)
            rc45 = c45[tri_index(ci[kk], cj[kk], L)].astype(np.float64)
            rc25 = c25[tri_index(ci[kk], cj[kk], L)].astype(np.float64)
            F2 = atomfeat.d2_features(ra[aa], ra[bb], sep, pcs[kk]) if B["smoothing_method"] != "A" else None
            if B["atom_model"] is None:      # D0 copy baseline
                p_in, p_tr = rc25, np.clip(rc45 - rc25, 0, 1)
            else:
                am = B["atom_model"]
                F = am.features(ra[aa], ra[bb], sep, esm_rows=CX[kk] if am.layout == "D792" else None,
                                pcs_rows=pcs[kk] if am.layout == "D2" else None)
                q25, q45 = am.conditional(F)
                p_in, p_tr, _ = combine_hierarchical(rc45, q25, q45)
            ew = _expected_weight(B, p_in, p_tr, rc45, F2)
            keep = (p_in + p_tr) >= cfg["STORE_MIN_PROB"]
            # strip-conditional weight E[w(D) | 4.55 < D <= 4.75, x] (Method-B regressor; S2-fit) -- used by the
            # post-prediction rHpy1 smoothing of predicted strip neighbours (postsmooth.py, mode 'conditional')
            sm = B["smoothing"]
            if sm.get("B") is not None and keep.any():
                F2k = F2[keep] if F2 is not None else atomfeat.d2_features(ra[aa[keep]], ra[bb[keep]], sep[keep],
                                                                          pcs[kk[keep]])
                ws = method_b_predict(sm["B"], F2k, sm["wbar"])
            else:
                ws = np.full(int(keep.sum()), sm["wbar"])
            scored += len(kk)
            stored += int(keep.sum())
            ew_dropped += float(ew[~keep].sum())
            frames.append(pd.DataFrame(dict(scope=np.int8(SCOPE_INTER), atom_i=aa[keep].astype(np.int32),
                                            atom_j=bb[keep].astype(np.int32), res_c25=rc25[keep].astype(np.float32),
                                            res_c45=rc45[keep].astype(np.float32), p_in=p_in[keep].astype(np.float32),
                                            p_tr=p_tr[keep].astype(np.float32), ew=ew[keep].astype(np.float32),
                                            ws=np.asarray(ws, dtype=np.float32))))
    # intra-residue pairs: empirical S2 prior given residue type (needed by MENV; only own group excluded)
    if cfg["EXPORT_INTRA_RESIDUE"] and n_atoms:
        ik, ia, ib = intra_residue_atom_pairs(tab["res_atom_start"], tab["res_atom_count"])
        lut = B["_intra_lut"]
        v = np.array([lut.get((int(x), int(y)), (np.nan, np.nan, np.nan)) for x, y in zip(ra[ia], ra[ib])]).reshape(-1, 3)
        missing = np.isnan(v[:, 0])
        if missing.any():
            meta["warnings"].append(f"{int(missing.sum())} intra-residue atom pairs absent from the S2 prior (set to 0)")
        v = np.nan_to_num(v, nan=0.0)
        keep = (v[:, 0] + v[:, 1]) >= cfg["STORE_MIN_PROB"]
        # strip-conditional weight from the residue-type prior: mean_weight = p_in + p_tr * E[w | strip]
        wbar = B["smoothing"]["wbar"]
        ws_i = np.where(v[:, 1] > 1e-9, (v[:, 2] - v[:, 0]) / np.maximum(v[:, 1], 1e-9), wbar)
        ws_i = np.clip(ws_i, 0.0, 1.0)
        frames.append(pd.DataFrame(dict(scope=np.int8(SCOPE_INTRA), atom_i=ia[keep].astype(np.int32),
                                        atom_j=ib[keep].astype(np.int32), res_c25=np.float32(np.nan),
                                        res_c45=np.float32(np.nan), p_in=v[keep, 0].astype(np.float32),
                                        p_tr=v[keep, 1].astype(np.float32), ew=v[keep, 2].astype(np.float32),
                                        ws=ws_i[keep].astype(np.float32))))
    atoms = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["scope", "atom_i", "atom_j", "res_c25", "res_c45", "p_in", "p_tr", "ew", "ws"])
    if len(atoms):
        atoms["region"] = assign_regions(atoms.p_in.to_numpy(), atoms.p_tr.to_numpy(), th["atom_inner"],
                                         th["atom_transition"])
    else:
        atoms["region"] = np.empty(0, np.int8)
    meta.update(n_atom_pairs_scored=int(scored), n_atom_pairs_stored=int(len(atoms)),
                n_inter_pairs_stored=int(stored), expected_weight_dropped_below_store_floor=ew_dropped,
                n_pred_inner=int((atoms.region == 1).sum()), n_pred_transition=int((atoms.region == 2).sum()),
                n_res_pred_le_4p55=int(np.nansum(c25 >= th["residue_le_4p55"])),
                n_res_pred_le_4p75=int(np.nansum(c45 >= th["residue_le_4p75"])),
                seconds=round(time.time() - t0, 2))
    return res, atoms, meta


def prediction_signatures(cfg, bundle_sha):
    """(signature written for NEW chains, {accepted signature: kind}).

    Chains written by the first notebook version (no 'pred_schema' key) contain exactly the same
    contact predictions (same bundle, same store floor, same ESM windows); they only lack the
    optional 'ws' column, so they are reused, never recomputed.  Signatures listed in
    s4_test_results/adopted_prediction_signatures.json (see resume.verify_and_adopt_equivalent_predictions)
    are accepted too."""
    base = {"bundle": bundle_sha, "store": cfg["STORE_MIN_PROB"], "intra": cfg["EXPORT_INTRA_RESIDUE"],
            "win": [cfg["ESM_WINDOW"], cfg["ESM_STRIDE"]]}
    current = signature_of(dict(base, pred_schema=2))          # 2: + strip-conditional weight column 'ws'
    accepted = {current: "current_v2", signature_of(base): "legacy_v1"}
    from .io_utils import read_json
    adopted = read_json(P(cfg, "s4_test_results", "adopted_prediction_signatures.json"), {}) or {}
    if adopted.get("current_bundle_sha256") == bundle_sha:
        for s in adopted.get("accepted_signatures", []):
            accepted.setdefault(s, "adopted_equivalent")
    return current, accepted


def s4_predict(cfg, log, extractor, s4, bundle_path=None):
    from .io_utils import npz_member
    bundle_path = bundle_path or P(cfg, "models", "final", "frozen_bundle.joblib")
    B = load_bundle(bundle_path)
    sig, accepted = prediction_signatures(cfg, B["sha256"])
    pdir, cdir = P(cfg, "s4_test_results", "predictions"), P(cfg, "s4_neighbourlists", "chains")
    pdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    limit = cfg["S4_PREDICT_MAX_CHAINS"]
    rows = []
    t0 = time.time()
    n_new = 0
    for k, r in enumerate(s4.itertuples()):
        uid = r.chain_uid
        base = dict(record_index=r.record_index, header=r.header, chain_uid=uid, pdb_id=r.pdb_id, chain_id=r.chain_id,
                    length=r.length, prediction_signature=sig, model_bundle_sha256=B["sha256"])
        rpath = pdir / f"{safe_name(uid)}.npz"
        apath = cdir / f"{safe_name(uid)}.parquet"
        mpath = pdir / f"{safe_name(uid)}.meta.json"
        if limit is not None and k >= limit:
            rows.append(dict(base, status="not_run_smoke_mode_limit", warnings="increase S4_PREDICT_MAX_CHAINS / use full mode"))
            continue
        old = npz_member(rpath, "signature")             # reads only the signature, not the arrays
        if old in accepted and apath.exists() and mpath.exists():
            import json
            rows.append(dict(base, **json.loads(mpath.read_text()), prediction_signature=old,
                             prediction_schema=accepted[old], status_detail="reused"))
            continue
        try:
            res, atoms, meta = predict_chain(r.sequence, extractor, B, cfg)
            res["signature"] = np.asarray(sig)
            res["chain_uid"] = np.asarray(uid)
            res["sequence"] = np.asarray(r.sequence)
            atomic_savez(rpath, **res)
            atomic_to_parquet(atoms, apath)
            status = "ok" if r.length >= 2 else "ok_no_residue_pairs"
            if meta["coverage"].get("windowed"):
                status = "ok_windowed_partial_pair_coverage" if meta["coverage"]["pairs_uncovered"] else "ok_windowed"
            meta = dict(meta, status=status, residue_file=str(rpath), atom_pair_file=str(apath),
                        warnings="; ".join(meta["warnings"]))
            meta["coverage"] = meta["coverage"]
            from .io_utils import atomic_write_json
            flat = {k2: v for k2, v in meta.items() if k2 != "coverage"}
            flat.update({f"coverage_{k2}": v for k2, v in meta["coverage"].items()})
            atomic_write_json(mpath, flat)
            rows.append(dict(base, **flat, prediction_schema="current_v2"))
            n_new += 1
        except Exception as exc:
            rows.append(dict(base, status=f"failed:{type(exc).__name__}", warnings=str(exc)))
            log(f"S4 prediction FAILED {uid}: {exc}")
        if (k + 1) % 100 == 0:
            el = time.time() - t0
            log(f"S4 predict {k + 1}/{len(s4)} | new {n_new} | {el / 60:.1f} min")
            pd.DataFrame(rows).to_csv(P(cfg, "s4_test_results", "prediction_progress_partial.csv"), index=False)
        _cuda_empty()
    man = pd.DataFrame(rows)
    man.to_csv(P(cfg, "s4_test_results", "prediction_manifest.csv"), index=False)
    log(f"S4 prediction statuses: {man.status.value_counts().to_dict()}")
    return man


def _cuda_empty():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def estimate_requirements(s4_lengths, n_s2_pdbs, cfg, stored_pairs_per_atom=12.0):
    """ORDER-OF-MAGNITUDE disk/runtime estimates (rough constants for a Colab T4 + 2 vCPU;
    replace with the measured per-chain timings printed by Cell 26 after the first chains)."""
    L = np.asarray(s4_lengths, dtype=np.float64)
    n_s2_pdbs = int(n_s2_pdbs or 0)
    pairs = float((L * (L - 1) / 2).sum())
    atoms = float((L * 7.8).sum())
    stored = atoms * stored_pairs_per_atom / 2
    est = {
        "s4_chains": int(len(L)), "s4_residue_pairs": pairs, "s4_canonical_atoms": atoms,
        "assumed_stored_atom_pairs_per_atom": stored_pairs_per_atom,
        "disk_GB_residue_prediction_npz": pairs * 4 / 1e9,
        "disk_GB_atom_pair_chain_parquet": stored * 14 / 1e9,
        "disk_GB_export_parts_csv_gz_plus_parquet": stored * 110 / 1e9,
        "disk_GB_export_parts_parquet_only": stored * 45 / 1e9,
        "disk_GB_s2_training_cache": (cfg["A_MAX_TRAIN_SAMPLES"] * 2640 + cfg["MAIN_MAX_TOTAL_ROWS"] * 1320) / 1e9 + 2.5,
        "disk_GB_structures_and_labels": n_s2_pdbs * 0.0003 + len(L) * 0.0001,
        "hours_esm_s4_T4": float((0.05 + 2.5e-6 * L ** 2).sum()) / 3600,
        "hours_lightgbm_residue_s4": pairs * 6e-6 / 3600,
        "hours_atom_level_s4": stored * 10 * 1.5e-6 / 3600,
        "hours_export": stored * 25e-6 / 3600,
    }
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in est.items()}


def project_from_manifest(man, n_total):
    """Project S4 totals from the chains predicted so far (measured, not assumed)."""
    ok = man[man.status.astype(str).str.startswith("ok")]
    if ok.empty:
        return {}
    f = n_total / len(ok)
    return dict(chains_done=int(len(ok)), projected_hours_prediction=round(float(ok.seconds.sum()) * f / 3600, 2),
                projected_stored_atom_pairs=int(ok.n_atom_pairs_stored.sum() * f),
                projected_GB_export=round(float(ok.n_atom_pairs_stored.sum()) * f * 125 / 1e9, 2))
