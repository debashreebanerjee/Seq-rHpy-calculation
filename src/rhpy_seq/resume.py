"""Resume safety for a project that already has trained models and S4 predictions on Drive.

Three versions of this notebook have run on users' Drives:
  v1  (first delivery)   RUN_SIGNATURE = hash(scientific config)          S4 file signature without 'pred_schema'
  v2  (MMseqs2 fix)      RUN_SIGNATURE = hash(config + S2-split hash)     S4 file signature with 'pred_schema': 2
  v3  (this version)     adopts whichever of the two the saved models were built with.

Nothing in this module writes to or deletes any existing checkpoint.  It only
  * decides which run signature the saved models were built with (adopt_saved_signature),
  * reports what is on Drive (inspect), and
  * stops training stages from silently re-training when the configuration no longer
    matches the frozen models (guard).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import P, SCIENTIFIC_KEYS, run_signature
from .io_utils import atomic_write_json, npz_member, read_json, safe_name, sha256_file, signature_of


def _split_sha(path):
    from .pipeline import split_sha_of
    return split_sha_of(pd.read_csv(path))


def frozen_paths(cfg):
    final = P(cfg, "models", "final")
    return final / "frozen_bundle.joblib", final / "frozen_selection.json"


def adopt_saved_signature(cfg, log=print):
    """Set cfg['RUN_SIGNATURE'] to the signature the saved models were built with.

    Candidates: base (v1) and base+split-hash (v2).  The frozen selection (or, before
    freezing, fit_report.json) records which one was used.  If neither matches, the
    configuration differs from the saved run: cfg['RESUME_STATE'] = 'mismatch' and the
    training stages refuse to retrain unless ALLOW_RETRAIN=True."""
    base = run_signature(cfg)
    cfg["RUN_SIGNATURE_BASE"] = base
    split_csv = P(cfg, "datasets", "s2_split.csv")
    cands = {base: "v1 (no split hash)"}
    if split_csv.exists():
        sha = _split_sha(split_csv)
        cfg["SPLIT_SHA"] = sha
        cands[signature_of({"base": base, "split": sha})] = "v2 (with split hash)"
    bpath, jpath = frozen_paths(cfg)
    sel = read_json(jpath, {}) or {}
    rep = read_json(P(cfg, "models", "candidates", "fit_report.json"), {}) or {}
    saved = sel.get("run_signature") or rep.get("run_signature")
    if saved is None:
        # fresh project (nothing trained yet): v3 behaves like v2
        cfg["RUN_SIGNATURE"] = list(cands)[-1]
        cfg["RESUME_STATE"] = "fresh"
        log(f"resume: no saved models; run signature {cfg['RUN_SIGNATURE']}")
    elif saved in cands:
        cfg["RUN_SIGNATURE"] = saved
        cfg["RESUME_STATE"] = "match"
        log(f"resume: saved models match this configuration ({cands[saved]}); run signature {saved}")
    else:
        cfg["RUN_SIGNATURE"] = list(cands)[-1]
        cfg["RESUME_STATE"] = "mismatch"
        cfg["RESUME_SAVED_SIGNATURE"] = saved
        log("resume: WARNING the saved models were built with a DIFFERENT configuration "
            f"(saved {saved}; candidates {list(cands)}). Training cells will refuse to retrain "
            "(set ALLOW_RETRAIN=True only if you really want new models). See config_diff() output.")
    return cfg["RUN_SIGNATURE"]


def config_diff(cfg):
    """Scientific keys that differ from the configuration saved by the earlier run."""
    saved = read_json(P(cfg, "reports", f"config_{cfg['RUN_MODE']}.json"), {}) or {}
    if not saved:
        other = "full" if cfg["RUN_MODE"] == "smoke" else "smoke"
        if P(cfg, "reports", f"config_{other}.json").exists():
            return pd.DataFrame([dict(key="RUN_MODE", saved=other, now=cfg["RUN_MODE"])])
        return pd.DataFrame(columns=["key", "saved", "now"])
    rows = []
    for k in SCIENTIFIC_KEYS:
        a, b = saved.get(k), cfg.get(k)
        if json.dumps(a, sort_keys=True, default=str) != json.dumps(b, sort_keys=True, default=str):
            rows.append(dict(key=k, saved=a, now=b))
    return pd.DataFrame(rows, columns=["key", "saved", "now"])


def guard(cfg, stage):
    """Called at the start of every training stage."""
    bpath, _ = frozen_paths(cfg)
    if cfg.get("RESUME_STATE") == "mismatch" and bpath.exists() and not cfg.get("ALLOW_RETRAIN"):
        raise RuntimeError(
            f"[{stage}] refused: a frozen model bundle exists but this configuration does not match the run "
            "that built it, so this stage would RETRAIN. Restore the earlier RUN_MODE / CONFIG_OVERRIDES "
            "(see resume.config_diff(cfg)), or set ALLOW_RETRAIN=True if retraining is really intended.")


def classify_prediction_file(npz_path, accepted):
    sig = npz_member(npz_path, "signature")
    if sig is None:
        return "missing_or_unreadable", None
    return accepted.get(sig, "other_bundle_or_settings"), sig


def completed_s4_chains(cfg, s4, bundle_sha, accepted=None, cache=True):
    """S4 records whose prediction files are complete and were produced by THIS frozen bundle.
    A small cache (keyed by file size + mtime) avoids re-opening every npz on every run."""
    from .predict import prediction_signatures
    if accepted is None:
        accepted = prediction_signatures(cfg, bundle_sha)[1]
    pdir, cdir = P(cfg, "s4_test_results", "predictions"), P(cfg, "s4_neighbourlists", "chains")
    cache_path = P(cfg, "s4_test_results", "prediction_file_check_cache.csv")
    cached = {}
    if cache and cache_path.exists():
        cdf = pd.read_csv(cache_path, dtype={"chain_uid": str})
        cached = {r.chain_uid: r for r in cdf.itertuples()}
    rows = []
    for r in s4.itertuples():
        stem = safe_name(r.chain_uid)
        rp, ap, mp = pdir / f"{stem}.npz", cdir / f"{stem}.parquet", pdir / f"{stem}.meta.json"
        if not (rp.exists() and ap.exists() and mp.exists()):
            rows.append(dict(chain_uid=r.chain_uid, status="not_predicted_yet"))
            continue
        st = rp.stat()
        key = (int(st.st_size), int(st.st_mtime))
        c = cached.get(r.chain_uid)
        if c is not None and (int(c.npz_size), int(c.npz_mtime)) == key and isinstance(c.signature, str):
            kind, sig = accepted.get(c.signature, "other_bundle_or_settings"), c.signature
        else:
            kind, sig = classify_prediction_file(rp, accepted)
        a = ap.stat()
        rows.append(dict(chain_uid=r.chain_uid, status=kind, signature=sig, npz_size=key[0], npz_mtime=key[1],
                         parquet_size=int(a.st_size), parquet_mtime=int(a.st_mtime), residue_file=str(rp),
                         atom_pair_file=str(ap), meta_file=str(mp)))
    df = pd.DataFrame(rows)
    if cache and len(df):
        keep = df[df.signature.notna()] if "signature" in df else df.iloc[0:0]
        if len(keep):
            from .io_utils import atomic_to_csv
            atomic_to_csv(keep[["chain_uid", "signature", "npz_size", "npz_mtime"]], cache_path)
    return df


def inspect(cfg, s4=None, log=print):
    """Read-only report of everything a resumed run depends on.  Writes reports/resume_inspection.json."""
    out = {}
    bpath, jpath = frozen_paths(cfg)
    out["frozen_bundle_exists"] = bpath.exists()
    sel = read_json(jpath, {}) or {}
    if bpath.exists():
        out["frozen_bundle_sha256"] = sha256_file(bpath)
        out["frozen_selection_sha_matches_file"] = sel.get("bundle_sha256") in (None, out["frozen_bundle_sha256"])
        out["frozen_at"] = sel.get("frozen_at")
        out["frozen_models"] = {k: sel.get(k) for k in ("residue_model", "atom_model", "smoothing_method")}
    out["run_signature_in_use"] = cfg.get("RUN_SIGNATURE")
    out["resume_state"] = cfg.get("RESUME_STATE")
    rep = read_json(P(cfg, "models", "candidates", "fit_report.json"), {}) or {}
    out["fit_stages_done"] = {k: (v == cfg.get("RUN_SIGNATURE")) for k, v in (rep.get("stages_done") or {}).items()}
    sd = P(cfg, "esm_features", "train_samples")
    out["train_sample_files"] = {role: len(list(sd.glob(f"{role}_*.npz"))) for role in ("fit", "calib")}
    vm = P(cfg, "validation_results", "validation_pass_manifest.csv")
    out["validation_chain_files"] = int(len(pd.read_csv(vm))) if vm.exists() else 0
    split_csv = P(cfg, "datasets", "s2_split.csv")
    out["s2_split_exists"] = split_csv.exists()
    if split_csv.exists() and out["train_sample_files"]["calib"]:
        # the split used for TRAINING is recorded by the sample file names; compare with the file on Drive
        sp = pd.read_csv(split_csv)
        role_of = dict(zip(sp.chain_uid.map(safe_name), sp.split))
        bad = 0
        for role, want in (("fit", "fit"), ("calib", "calibration")):
            for f in sd.glob(f"{role}_*.npz"):
                if role_of.get(f.stem[len(role) + 1:]) != want:
                    bad += 1
        out["split_file_consistent_with_training_samples"] = bad == 0
        out["split_inconsistencies"] = bad
    out["posthoc_v2_frozen"] = P(cfg, "models", "final", "posthoc_smoothing.json").exists()
    out["probabilistic_smoothing_frozen"] = P(cfg, "models", "final", "probabilistic_smoothing.json").exists()
    if s4 is not None and bpath.exists():
        comp = completed_s4_chains(cfg, s4, out["frozen_bundle_sha256"])
        out["s4_records"] = int(len(s4))
        out["s4_prediction_files"] = comp.status.value_counts().to_dict()
    atomic_write_json(P(cfg, "reports", "resume_inspection.json"), out)
    verdict = []
    if out["frozen_bundle_exists"] and cfg.get("RESUME_STATE") == "match":
        verdict.append("OK: frozen models match this configuration; no retraining will happen.")
    elif cfg.get("RESUME_STATE") == "mismatch":
        verdict.append("STOP: configuration differs from the saved run -> fix CONFIG (see config_diff).")
    if out.get("split_file_consistent_with_training_samples") is False:
        verdict.append("WARNING: s2_split.csv on Drive differs from the split the models were trained with; "
                       "the new smoothing stage uses the training-sample files and validation files directly.")
    if out.get("s4_prediction_files"):
        n_ok = sum(v for k, v in out["s4_prediction_files"].items() if k in ("current_v2", "legacy_v1"))
        verdict.append(f"S4: {n_ok} chains predicted with the frozen bundle will be REUSED.")
        if out["s4_prediction_files"].get("other_bundle_or_settings"):
            verdict.append(f"S4: {out['s4_prediction_files']['other_bundle_or_settings']} chain files come from a "
                           "different bundle/settings and would be re-predicted by CELL 26 (they are not deleted "
                           "until then).")
    out["verdict"] = verdict
    for v in verdict:
        log(v)
    return out


def verify_and_adopt_equivalent_predictions(cfg, log, extractor, s4, n_check=5, seed=0,
                                            max_abs_diff=1e-3, min_region_agreement=0.999):
    """Optional.  S4 chain files written under an EARLIER freeze of the same models (the old notebook
    re-froze the bundle on every 'Run all', changing its hash) are not reused automatically.  This
    re-predicts a few of them with the CURRENT bundle and, if the stored predictions are reproduced
    (same atom pairs, |delta p| <= max_abs_diff, region agreement >= min_region_agreement), records
    their signature as accepted.  Nothing is overwritten or deleted.  Needs the ESM extractor."""
    from .io_utils import load_npz_checked
    from .predict import load_bundle, predict_chain
    bpath, _ = frozen_paths(cfg)
    B = load_bundle(bpath)
    comp = completed_s4_chains(cfg, s4, B["sha256"], cache=False)
    other = comp[comp.status == "other_bundle_or_settings"] if len(comp) else comp
    out_path = P(cfg, "s4_test_results", "adopted_prediction_signatures.json")
    prev = read_json(out_path, {}) or {}
    if prev.get("current_bundle_sha256") != B["sha256"]:
        prev = {}
    accepted = list(prev.get("accepted_signatures", []))
    evidence = list(prev.get("evidence", []))
    if other.empty:
        log("adopt: no chain files from other bundles/settings")
        return prev
    seqs = dict(zip(s4.chain_uid, s4.sequence))
    for sg, grp in other.groupby("signature"):
        pick = grp.sample(n=min(n_check, len(grp)), random_state=seed)
        ok_all = True
        for r in pick.itertuples():
            res, atoms, _ = predict_chain(seqs[r.chain_uid], extractor, B, cfg)
            old = pd.read_parquet(r.atom_pair_file)
            oldres = load_npz_checked(r.residue_file) or {}
            key = ["scope", "atom_i", "atom_j"]
            m = old.merge(atoms, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
            both = m[m["_merge"] == "both"]
            overlap = len(both) / max(len(m), 1)
            dp = max(float(np.nanmax(np.abs(both[f"{c}_old"] - both[f"{c}_new"]))) if len(both) else 0.0
                     for c in ("p_in", "p_tr"))
            agree = float((both.region_old == both.region_new).mean()) if len(both) else 1.0
            dres = float(np.nanmax(np.abs(oldres["c45"].astype(np.float32) - res["c45"].astype(np.float32)))) \
                if "c45" in oldres and len(res["c45"]) else 0.0
            same = overlap >= min_region_agreement and agree >= min_region_agreement and dp <= max_abs_diff \
                and dres <= 2e-3
            evidence.append(dict(signature=sg, chain_uid=r.chain_uid, pair_overlap=overlap, region_agreement=agree,
                                 max_abs_delta_p=dp, max_abs_delta_residue_c45=dres, reproduced=bool(same)))
            ok_all &= bool(same)
        if ok_all:
            accepted.append(sg)
            log(f"adopt: signature {sg} ({len(grp)} chains) reproduced on {len(pick)} re-predicted chains -> accepted")
        else:
            log(f"adopt: signature {sg} NOT reproduced -> those {len(grp)} chains will be re-predicted by CELL 26")
    rec = dict(current_bundle_sha256=B["sha256"], accepted_signatures=sorted(set(accepted)), evidence=evidence,
               rule=f"same atom pairs (>= {min_region_agreement}), |dp| <= {max_abs_diff}, "
                    f"region agreement >= {min_region_agreement}, |d residue c45| <= 2e-3",
               checked_at=pd.Timestamp.now().isoformat(timespec="seconds"))
    atomic_write_json(out_path, rec)
    return rec
