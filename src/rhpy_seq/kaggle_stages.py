"""Kaggle stage drivers: every stage reads its inputs from Google Drive and writes its outputs back to Drive.

Order (each stage is restartable and skips work that is already on Drive and unchanged):
  K-A  stage_s4_predict                 continue the S4 contact prediction (GPU; only chains not yet on Drive)
  K-B  stage_freeze_probabilistic_smoothing   S2 strip-smoothing models (CELL 24b; skipped when already frozen)
  K-C  stage_neighbour_lists            Files A-E: inner list (0-4.55 A, weight 1) and strip list (4.55-4.75 A,
                                        smoothed weight) per S4 chain                              (= CELL 26b)
  K-D  stage_nonredundant               File F: non-redundant contact list per functional group
  K-E  stage_rhpy                       File G: Hpy_A, Hpy_s, BF = 1 - RSA, tHpy, rHpy per functional group
  K-F  stage_oracle (optional)          same scheme with TRUE contacts from the S4 structures (error decomposition)
  K-G  stage_compare                    predicted vs actual rHpy: scores, tables, figures

Drive layout (inside the project folder):
  inputs/                         S4 FASTA, rsa_predictions_raw.json, actual rHpy file(s), menv_run_summary.csv
  s4_test_results/predictions/    per-chain residue-pair predictions (+ meta)          [K-A writes]
  s4_neighbourlists/chains/       per-chain stored atom pairs                          [K-A writes]
  s4_probabilistic_smoothing/     Files A-E parts + INDEX                              [K-C writes]
  s4_rhpy/                        File F, File G (and oracle) parts + INDEX_rhpy.csv   [K-D, K-E, K-F write]
  rhpy_comparison/                scores, tables, merged predicted-vs-actual table     [K-G writes]
  figures/rhpy_comparison/        figures                                              [K-G writes]
  reference_tables/               Rekker constants, groups, Hpy_s used                 [setup writes]
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import menv_tables as MT
from . import rhpy_compute as RC
from .io_utils import (atomic_to_csv, atomic_to_parquet, atomic_write_json, get_logger, npz_member, read_json,
                       safe_name, sha256_file, signature_of)
from .kaggle_drive import connect

PS = "s4_probabilistic_smoothing"
RH = "s4_rhpy"
CMP = "rhpy_comparison"
PRED = "s4_test_results/predictions"
CHAINS = "s4_neighbourlists/chains"
FILES_PS = dict(A="S4_neighbours_0_to_4p55", B="S4_neighbours_4p55_to_4p75", C="S4_annular_distance_distribution",
                D="S4_rhpy1_weighted_neighbours", E="S4_rhpy1_atomwise_neighbours")
FILE_ORACLE = "S4_group_rhpy_oracle"
CORE_FILES = ["models/final/frozen_bundle.joblib", "models/final/frozen_selection.json",
              "models/final/probabilistic_smoothing_bundle.joblib", "models/final/probabilistic_smoothing.json",
              "models/candidates/fit_report.json", "datasets/s2_split.csv", "datasets/s4_chains.csv",
              "reports/config_full.json", "reports/config_smoke.json",
              "s4_test_results/prediction_file_check_cache.csv", "s4_test_results/adopted_prediction_signatures.json",
              f"{PS}/INDEX_probabilistic_smoothing.csv", f"{PS}/kaggle_shard_state.csv", f"{RH}/INDEX_rhpy.csv"]
D_COLUMNS = ["chain_uid", "pair_id", "res_i_idx0", "res_i_aa", "atom_i", "res_j_idx0", "res_j_aa", "atom_j",
             "predicted_region", "rhpy1_weight"]
KAGGLE_KINDS = ("current_v2", "legacy_v1", "adopted_equivalent")


import contextlib


@contextlib.contextmanager
def file_lock(path):
    """Exclusive advisory lock (fcntl) so that parallel worker processes can update the shared INDEX / state
    CSVs safely: every update re-reads the file inside the lock and merges its own rows (HPC parallel version)."""
    import fcntl
    lp = Path(str(path) + ".lock")
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def part_rel(sub, name, k, ext="parquet"):
    return f"{sub}/{name}_parts/{name}_part{int(k):04d}.{ext}"


class Project:
    """cfg + Drive sync + logger + S4 table, shared by every stage."""

    def __init__(self, cfg, sync, log, s4):
        self.cfg, self.sync, self.log, self.s4 = cfg, sync, log, s4
        self.seqs = dict(zip(s4.chain_uid, s4.sequence))
        self.lengths = {k: len(v) for k, v in self.seqs.items()}

    def L(self, rel):
        return self.sync.local / rel

    def push_logs(self):
        self.sync.push_dir("logs")

    def read_csv(self, rel, **kw):
        p = self.L(rel)
        return pd.read_csv(p, **kw) if p.exists() and p.stat().st_size > 0 else None


# ----------------------------------------------------------------------------
# set-up
# ----------------------------------------------------------------------------

def open_project(local_root, remote_root, run_mode="full", overrides=None, sync_mode=None, fasta_name=None):
    t0 = time.time()
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    boot_log = print
    sync = connect(local_root, remote_root, sync_mode, log=boot_log)
    sync.pull(CORE_FILES)
    # inputs: small files only (FASTA / docx / csv / summary); big inputs are pulled by their stage
    inp = sync.lsjson("inputs", recursive=True)
    if len(inp):
        small = inp[(~inp.IsDir) & (inp.Size < 200e6) &
                    inp.Name.str.lower().str.endswith((".fasta", ".fa", ".faa", ".txt", ".docx", ".csv"))]
        small = small[~small.Path.str.contains("/")]          # top level of inputs/ only
        sync.pull([f"inputs/{p}" for p in small.Path])
    cfg = C.make_config(local_root, run_mode, **(overrides or {}))
    cfg["_SESSION"] = time.strftime("%Y%m%d_%H%M%S")
    logger = get_logger(cfg["PATHS"]["logs"], file_name=f"kaggle_{time.strftime('%Y%m%d_%H%M%S')}.log")
    log = logger.info
    sync.log = log
    from . import resume
    resume.adopt_saved_signature(cfg, log)
    if cfg["RESUME_STATE"] == "mismatch":
        diff = resume.config_diff(cfg)
        log("WARNING configuration differs from the run that trained the frozen models:\n" + diff.to_string())
        log("The rHpy stages only READ the frozen models, so they are unaffected; fix RUN_MODE / CONFIG_OVERRIDES "
            "before running anything that would train.")
    s4 = _load_s4(cfg, log, fasta_name)
    K = Project(cfg, sync, log, s4)
    files = MT.write_reference_tables(local_root / "reference_tables")
    sync.push([sync.rel(f) for f in files])
    log(f"project ready in {time.time() - t0:.0f}s: {len(s4)} S4 chains; local copy {local_root}; Drive {remote_root}")
    return K


def _load_s4(cfg, log, fasta_name=None):
    from . import datasets
    inp = C.P(cfg, "inputs")
    cands = []
    if fasta_name:
        cands = [inp / fasta_name]
    else:
        for pat in ("*s4*dedup*.fasta", "*s4*.fasta", "*S4*.fasta", "*.fasta", "*.fa", "*.faa"):
            cands += sorted(inp.glob(pat))
    cands = [c for c in cands if c.exists()]
    if cands:
        s4 = datasets.load_s4_fasta(cands[0])
        log(f"S4 FASTA {cands[0].name}: {len(s4)} records")
        return s4
    csv = C.P(cfg, "datasets", "s4_chains.csv")
    if csv.exists():
        s4 = pd.read_csv(csv, dtype={"chain_id": str})
        log(f"S4 chains from datasets/s4_chains.csv: {len(s4)} records")
        return s4
    raise FileNotFoundError("S4 FASTA not found in inputs/ on Drive (and no datasets/s4_chains.csv)")


# ----------------------------------------------------------------------------
# what is already predicted on Drive
# ----------------------------------------------------------------------------

def prediction_inventory(K):
    p, c = K.sync.lsjson(PRED), K.sync.lsjson(CHAINS)

    def pick(df, suf):
        if df.empty:
            return pd.DataFrame(columns=["Size", "mtime"])
        d = df[df.Name.str.endswith(suf)].copy()
        d.index = d.Name.str[: -len(suf)]
        return d[~d.index.duplicated()]
    npz, meta, pq = pick(p, ".npz"), pick(p, ".meta.json"), pick(c, ".parquet")
    inv = K.s4[["chain_uid", "record_index", "pdb_id", "chain_id", "length"]].copy()
    inv["stem"] = inv.chain_uid.map(safe_name)
    inv["npz_size"], inv["npz_mtime"] = inv.stem.map(npz.Size), inv.stem.map(npz.mtime)
    inv["parquet_size"], inv["parquet_mtime"] = inv.stem.map(pq.Size), inv.stem.map(pq.mtime)
    inv["has_meta"] = inv.stem.isin(meta.index)
    inv["complete"] = inv.npz_size.notna() & inv.parquet_size.notna() & inv.has_meta
    return inv


def classify_predictions(K, inv, bundle_sha, verify_unknown=True, batch=200):
    """status per chain: current_v2 / legacy_v1 / adopted_equivalent (reusable), other_bundle_or_settings,
    not_predicted_yet.  Signatures come from the Drive cache (size + time must match) or are read from the npz."""
    from .predict import prediction_signatures
    cfg = K.cfg
    _, accepted = prediction_signatures(cfg, bundle_sha)
    cache_rel = "s4_test_results/prediction_file_check_cache.csv"
    cache = K.read_csv(cache_rel, dtype={"chain_uid": str})
    inv = inv.copy()
    inv["signature"] = None
    if cache is not None and len(cache):
        cache = cache.drop_duplicates("chain_uid", keep="last").set_index("chain_uid")
        cs, cz, cm = (inv.chain_uid.map(cache[c]) for c in ("signature", "npz_size", "npz_mtime"))
        ok = inv.complete & (cz == inv.npz_size) & ((cm - inv.npz_mtime).abs() <= 2)
        inv.loc[ok, "signature"] = cs[ok]
    unknown = inv.index[inv.complete & inv.signature.isna()]
    if verify_unknown and len(unknown):
        K.log(f"reading the signature of {len(unknown)} predicted chain file(s) not in the Drive cache")
        for s in range(0, len(unknown), batch):
            idx = unknown[s: s + batch]
            rels = [f"{PRED}/{st}.npz" for st in inv.loc[idx, "stem"]]
            K.sync.pull(rels, missing_ok=False)
            inv.loc[idx, "signature"] = [npz_member(K.L(r), "signature") for r in rels]
            K.sync.drop_local(rels)
    inv["status"] = np.where(~inv.complete, "not_predicted_yet",
                             inv.signature.map(lambda s: accepted.get(s, "other_bundle_or_settings") if s else
                                               "missing_or_unreadable"))
    _update_cache(K, inv[inv.complete & inv.signature.notna()])
    K.log(f"S4 prediction files on Drive: {inv.status.value_counts().to_dict()}")
    return inv


def _update_cache(K, rows):
    rel = "s4_test_results/prediction_file_check_cache.csv"
    old = K.read_csv(rel, dtype={"chain_uid": str})
    new = rows[["chain_uid", "signature", "npz_size", "npz_mtime"]].copy()
    new["npz_size"], new["npz_mtime"] = new.npz_size.astype("int64"), new.npz_mtime.astype("int64")
    allr = pd.concat([old, new], ignore_index=True) if old is not None else new
    allr = allr.drop_duplicates("chain_uid", keep="last")
    atomic_to_csv(allr, K.L(rel))
    K.sync.push([rel])


# ----------------------------------------------------------------------------
# K-A  continue S4 prediction (GPU)
# ----------------------------------------------------------------------------

def stage_s4_predict(K, extractor, max_new_chains=None, batch_size=20, order="forward", redo_other_bundle=True):
    """Predict the S4 chains that are not yet on Drive with the FROZEN bundle; push after every batch.
    order='reverse' starts at the end of the FASTA (use it while another session works from the start)."""
    from . import predict
    cfg, log = K.cfg, K.log
    bpath = C.P(cfg, "models", "final", "frozen_bundle.joblib")
    if not bpath.exists():
        raise FileNotFoundError("models/final/frozen_bundle.joblib is not on Drive: the contact models must be "
                                "trained and frozen first (Colab notebook, CELLS 8-24)")
    B = predict.load_bundle(bpath)
    sig, _ = predict.prediction_signatures(cfg, B["sha256"])
    inv = classify_predictions(K, prediction_inventory(K), B["sha256"])
    want = {"not_predicted_yet", "missing_or_unreadable"} | ({"other_bundle_or_settings"} if redo_other_bundle else set())
    todo = inv[inv.status.isin(want)]
    if cfg.get("S4_PREDICT_MAX_CHAINS"):
        todo = todo[todo.record_index < cfg["S4_PREDICT_MAX_CHAINS"]]
    todo = todo.sort_values("record_index", ascending=(order != "reverse"))
    if max_new_chains:
        todo = todo.head(int(max_new_chains))
    log(f"S4 prediction: {len(todo)} chain(s) to predict in this session ({order} order)")
    s4i = K.s4.set_index("chain_uid")
    t0, done, rows = time.time(), 0, []
    for s in range(0, len(todo), batch_size):
        batch = todo.iloc[s: s + batch_size]
        rels, cache_rows = [], []
        for r in batch.itertuples():
            rec = s4i.loc[r.chain_uid]
            out = _predict_one(cfg, log, extractor, B, sig, r.chain_uid, rec)
            rows.append(out)
            if str(out.get("status", "")).startswith("ok"):
                stem = safe_name(r.chain_uid)
                rr = [f"{PRED}/{stem}.npz", f"{PRED}/{stem}.meta.json", f"{CHAINS}/{stem}.parquet"]
                rels += rr
                st = K.L(rr[0]).stat()
                cache_rows.append(dict(chain_uid=r.chain_uid, signature=sig, npz_size=st.st_size,
                                       npz_mtime=int(st.st_mtime)))
        K.sync.push(rels)
        if cache_rows:
            _update_cache(K, pd.DataFrame(cache_rows))
        man_rel = f"s4_test_results/kaggle_prediction_manifest_{K.cfg.get('_SESSION', 'session')}.csv"
        atomic_to_csv(pd.DataFrame(rows), K.L(man_rel))
        K.sync.push([man_rel])
        K.sync.drop_local([r for r in rels if not r.endswith(".json")])
        done += len(batch)
        el = time.time() - t0
        log(f"S4 predict: {done}/{len(todo)} chains this session, {el / 60:.1f} min "
            f"({el / max(done, 1):.1f} s/chain); pushed to Drive")
        K.push_logs()
    return pd.DataFrame(rows)


def _predict_one(cfg, log, extractor, B, sig, uid, rec):
    """predict.s4_predict for ONE chain (same files, same signature)."""
    from . import predict
    from .io_utils import atomic_savez
    stem = safe_name(uid)
    rpath = C.P(cfg, "s4_test_results", "predictions", f"{stem}.npz")
    apath = C.P(cfg, "s4_neighbourlists", "chains", f"{stem}.parquet")
    mpath = C.P(cfg, "s4_test_results", "predictions", f"{stem}.meta.json")
    rpath.parent.mkdir(parents=True, exist_ok=True)
    apath.parent.mkdir(parents=True, exist_ok=True)
    base = dict(record_index=int(rec.record_index), chain_uid=uid, pdb_id=rec.pdb_id, chain_id=rec.chain_id,
                length=int(rec.length), prediction_signature=sig, model_bundle_sha256=B["sha256"])
    try:
        res, atoms, meta = predict.predict_chain(rec.sequence, extractor, B, cfg)
        res["signature"] = np.asarray(sig)
        res["chain_uid"] = np.asarray(uid)
        res["sequence"] = np.asarray(rec.sequence)
        atomic_savez(rpath, **res)
        atomic_to_parquet(atoms, apath)
        status = "ok" if rec.length >= 2 else "ok_no_residue_pairs"
        if meta["coverage"].get("windowed"):
            status = "ok_windowed_partial_pair_coverage" if meta["coverage"]["pairs_uncovered"] else "ok_windowed"
        meta = dict(meta, status=status, residue_file=str(rpath), atom_pair_file=str(apath),
                    warnings="; ".join(meta["warnings"]))
        flat = {k: v for k, v in meta.items() if k != "coverage"}
        flat.update({f"coverage_{k}": v for k, v in meta["coverage"].items()})
        atomic_write_json(mpath, flat)
        predict._cuda_empty()
        return dict(base, **flat, prediction_schema="current_v2", written_by="kaggle")
    except Exception as exc:              # noqa: BLE001
        log(f"S4 prediction FAILED {uid}: {exc}")
        return dict(base, status=f"failed:{type(exc).__name__}", warnings=str(exc))


# ----------------------------------------------------------------------------
# K-B  freeze the probabilistic strip smoothing (S2 only)
# ----------------------------------------------------------------------------

def stage_freeze_probabilistic_smoothing(K, force=False, figures=True):
    from . import probsmooth
    cfg, log, sync = K.cfg, K.log, K.sync
    j = C.P(cfg, "models", "final", "probabilistic_smoothing.json")
    if j.exists() and C.P(cfg, "models", "final", "probabilistic_smoothing_bundle.joblib").exists() and not force:
        prev = read_json(j, {})
        log(f"probabilistic smoothing already frozen on Drive (method {prev.get('selected_method')}): reused")
        return prev
    calib = sync.lsjson("esm_features/train_samples")
    n_calib = int(calib.Name.str.startswith("calib_").sum()) if len(calib) else 0
    if n_calib == 0 or not sync.exists("validation_results/validation_pass_manifest.csv"):
        raise FileNotFoundError("cannot fit the strip smoothing: esm_features/train_samples/calib_*.npz or "
                                "validation_results/validation_pass_manifest.csv is not on Drive (the S2 training and "
                                "validation cells of the Colab notebook must have run)")
    log(f"pulling {n_calib} S2 calibration-fold sample files, the validation chain files and FIT labels "
        "(CPU stage, large download)")
    sync.pull_dir("esm_features/train_samples", include="calib_*.npz")
    sync.pull_dir("esm_features/train_samples", include="fit_*.npz")
    man_rel = "validation_results/validation_pass_manifest.csv"
    sync.pull([man_rel])
    man = pd.read_csv(K.L(man_rel))
    man["file"] = man.file.astype(str).map(lambda f: "validation_results/" + f.split("validation_results/", 1)[1]
                                           if "validation_results/" in f else f)
    sync.pull(list(man.file))
    man["file"] = man.file.map(lambda r: str(K.L(r)))
    atomic_to_csv(man, K.L(man_rel))            # local paths; this local copy is never pushed
    fits = sorted(C.P(cfg, "esm_features", "train_samples").glob("fit_*.npz"))
    uids = [npz_member(f, "chain_uid") for f in fits]
    sync.pull([f"pdb_ground_truth/S2/{safe_name(u)}.npz" for u in uids if u])
    out = probsmooth.freeze_probabilistic_smoothing(cfg, log, s4=K.s4)
    sync.push(["models/final/probabilistic_smoothing.json", "models/final/probabilistic_smoothing_bundle.joblib"])
    sync.push_dir("validation_results/probabilistic_smoothing")
    if figures:
        try:
            from . import plots_ps
            plots_ps.make_all(cfg, log)
            sync.push_dir("figures/probabilistic_smoothing")
        except Exception as exc:          # noqa: BLE001
            log(f"figures skipped: {exc}")
    return out


# ----------------------------------------------------------------------------
# K-C  neighbour lists (Files A-E)
# ----------------------------------------------------------------------------

class _ConstantStripModel:
    """Fallback when no smoothing bundle is frozen yet: every strip pair gets the S2 mean weight (Method A)."""

    def __init__(self, q):
        self.q = np.asarray(q, dtype=np.float64)

    def predict_q(self, F):
        return np.tile(self.q, (len(F), 1))

    def predict(self, F):
        return np.full(len(F), float(self.q @ np.array([121, 87, 41, 7]) / 128))


def load_smoothing(K, contact_bundle_path):
    from .probsmooth_apply import bin_edges, bin_integrated_weights, load_ps_bundle, ps_bundle_path
    p = ps_bundle_path(K.cfg)
    contact_sha = sha256_file(contact_bundle_path)
    if p.exists():
        PSB = load_ps_bundle(p)
        if PSB["contact_bundle_sha256"] != contact_sha:
            raise RuntimeError("the smoothing bundle on Drive was frozen for a different contact bundle; run "
                               "stage_freeze_probabilistic_smoothing(K, force=True)")
        return PSB, contact_sha
    if not K.cfg.get("KAGGLE_ALLOW_FALLBACK_WBAR", True):
        raise FileNotFoundError("models/final/probabilistic_smoothing_bundle.joblib not on Drive; run stage K-B")
    import joblib
    Bc = joblib.load(contact_bundle_path)
    wbar = float(Bc["smoothing"]["wbar"])
    wk = bin_integrated_weights(4, K.cfg["SWITCH_FUNCTION"])
    # q such that sum q_k wbar_k = wbar (closest to uniform): two-point mix of uniform and the end bins
    q = np.full(4, 0.25)
    t = (wbar - 0.5) / (wk[0] - wk[-1]) * 2
    q = np.clip(q + np.array([t, 0, 0, -t]) / 2, 0, 1)
    q /= q.sum()
    K.log(f"WARNING: no frozen strip-smoothing bundle on Drive -> FALLBACK: constant strip weight wbar = {wbar:.4f} "
          "(Method A of the contact bundle).  Run stage K-B to use the S2-fitted conditional weights.")
    PSB = dict(version="fallback_wbar", n_bins=4, bin_edges=list(map(float, bin_edges(4))),
               bin_weights_analytic=list(map(float, wk)), wbar_A=wbar, D=_ConstantStripModel(q),
               B=_ConstantStripModel(q), intra_table=pd.DataFrame(columns=["ra_lo", "ra_hi", "n_strip", "q1", "q2",
                                                                         "q3", "q4", "w_cond_mean"]),
               intra_marginal_q=q, intra_wbar=wbar, selected_method="A", contact_bundle_sha256=contact_sha,
               s4_used_for_any_decision=False, sha256=f"fallback_wbar_{contact_sha[:16]}")
    return PSB, contact_sha


def stage_neighbour_lists(K, max_shards=None, shards=None):
    """Files A-E for every S4 chain whose prediction is complete on Drive (Kaggle version of CELL 26b).
    Per shard of SHARD_CHAINS FASTA records: pull the chain files, smooth, write the five parts, push, delete
    the local copies.  A shard is skipped when its set of completed chains and the bundles are unchanged."""
    from . import resume
    from .probsmooth_apply import file_tables, smooth_chain, summarize
    cfg, log, sync = K.cfg, K.log, K.sync
    bpath = C.P(cfg, "models", "final", "frozen_bundle.joblib")
    PSB, contact_sha = load_smoothing(K, bpath)
    inv = prediction_inventory(K)
    shard_size = int(cfg["SHARD_CHAINS"])
    inv["shard"] = inv.record_index // shard_size
    comp_all = inv[inv.complete]
    idx_rel, st_rel = f"{PS}/INDEX_probabilistic_smoothing.csv", f"{PS}/kaggle_shard_state.csv"
    index = K.read_csv(idx_rel)
    if index is None:
        index = pd.DataFrame(columns=["file", "name", "part", "path", "rows", "chains", "shard_signature", "sha256",
                                      "written_at", "relpath", "written_by"])
    state = K.read_csv(st_rel)
    state = state if state is not None else pd.DataFrame(columns=["part", "listing_signature", "chains", "written_at"])
    remote_parts = {f: set(sync.lsjson(f"{PS}/{n}_parts").Name) for f, n in FILES_PS.items()}
    colab_root = cfg.get("KAGGLE_COLAB_PROJECT_ROOT", "/content/drive/MyDrive/Sequence_Only_rHpy1_S2_to_S4")
    written = skipped = 0
    t0 = time.time()
    for k, grp in comp_all.groupby("shard", sort=True):
        if shards is not None and int(k) not in set(shards):
            continue
        grp = grp.sort_values("record_index")
        lsig = signature_of({"ps": PSB["sha256"], "contact": contact_sha, "scope_c": cfg.get("PS_FILE_C_SCOPE", "strip"),
                             "q_in_D": True,
                             "chains": [[r.chain_uid, int(r.npz_size), int(r.npz_mtime), int(r.parquet_size),
                                         int(r.parquet_mtime)] for r in grp.itertuples()]})
        names = {f: Path(part_rel(PS, n, k)).name for f, n in FILES_PS.items()}
        prev = state[state.part == k]
        all_parts = all(names[f] in remote_parts[f] for f in FILES_PS)
        if len(prev) and prev.listing_signature.iloc[-1] == lsig and all_parts:
            skipped += 1
            continue
        if not len(prev) and all_parts and cfg.get("KAGGLE_TRUST_COLAB_SHARDS", True):
            # shard written by the Colab notebook (CELL 26b): adopt it if it covers exactly these chains and is
            # newer than every chain file in it (no re-computation; File C supplies the strip-bin q's later)
            irow = index[(index.part == k) & (index.file == "A")]
            if len(irow) and int(irow.chains.iloc[-1]) == len(grp):
                try:
                    t_written = pd.Timestamp(str(irow.written_at.iloc[-1]), tz="UTC").timestamp()
                except (ValueError, TypeError):
                    t_written = -1
                if t_written >= max(grp.npz_mtime.max(), grp.parquet_mtime.max()):
                    state = pd.concat([state, pd.DataFrame([dict(part=int(k), listing_signature=lsig,
                                                                 chains=int(len(grp)), written_at="adopted_colab")])])
                    atomic_to_csv(state, K.L(st_rel))
                    sync.push([st_rel])
                    skipped += 1
                    continue
        if max_shards is not None and written >= max_shards:
            log(f"neighbour lists: stopping after {written} shard(s) (max_shards)")
            break
        rels = []
        for st in grp.stem:
            rels += [f"{PRED}/{st}.npz", f"{PRED}/{st}.meta.json", f"{CHAINS}/{st}.parquet"]
        sync.pull(rels, missing_ok=False)
        sub = K.s4[K.s4.chain_uid.isin(grp.chain_uid)]
        comp = resume.completed_s4_chains(cfg, sub, contact_sha, cache=False)
        ok = comp[comp.status.isin(KAGGLE_KINDS)].merge(sub[["chain_uid", "pdb_id", "chain_id", "record_index"]],
                                                        on="chain_uid", how="left").sort_values("record_index")
        acc = {f: [] for f in FILES_PS}
        for r in ok.itertuples():
            pairs, atoms = smooth_chain(cfg, r, dict(residue_file=r.residue_file, atom_pair_file=r.atom_pair_file),
                                        PSB, contact_sha, r.status)
            tabs = file_tables(pairs, atoms, cfg.get("PS_FILE_C_SCOPE", "strip"))
            D = tabs["D"].copy()
            strip_rows = pairs.loc[D.index, "region_code"].to_numpy() == 2
            for qc in [c for c in pairs.columns if c.startswith("q_bin")]:
                D[qc] = np.where(strip_rows, pairs.loc[D.index, qc].to_numpy(), np.nan)
            tabs["D"] = D
            for f, df in tabs.items():
                acc[f].append(df)
        sig = signature_of({"ps": PSB["sha256"], "contact": contact_sha, "scope_c": cfg.get("PS_FILE_C_SCOPE", "strip"),
                            "chains": [[r.chain_uid, r.signature, int(r.npz_size), int(r.npz_mtime),
                                        int(r.parquet_size), int(r.parquet_mtime)] for r in ok.itertuples()]})
        rows, out_rels = [], []
        for f, n in FILES_PS.items():
            df = pd.concat(acc[f], ignore_index=True) if acc[f] else pd.DataFrame()
            rel = part_rel(PS, n, k)
            atomic_to_parquet(df, K.L(rel))
            out_rels.append(rel)
            rows.append(dict(file=f, name=n, part=int(k), path=f"{colab_root}/{rel}", rows=int(len(df)),
                             chains=int(len(ok)), shard_signature=sig, sha256=sha256_file(K.L(rel)),
                             written_at=time.strftime("%Y-%m-%d %H:%M:%S"), relpath=rel, written_by="kaggle"))
        man_rel = f"{PS}/shard_manifests/shard_{int(k):04d}.csv"
        atomic_to_csv(ok[["chain_uid", "pdb_id", "chain_id", "record_index", "status"]], K.L(man_rel))
        sync.push(out_rels + [man_rel])
        with file_lock(K.L(idx_rel)):
            cur = K.read_csv(idx_rel)
            index = cur if cur is not None else index
            index = pd.concat([index[index.part != k], pd.DataFrame(rows)], ignore_index=True).sort_values(["part",
                                                                                                          "file"])
            atomic_to_csv(index, K.L(idx_rel))
            cur = K.read_csv(st_rel)
            state = cur if cur is not None else state
            state = pd.concat([state[state.part != k], pd.DataFrame([dict(part=int(k), listing_signature=lsig,
                                                                           chains=int(len(ok)),
                                                                           written_at=time.strftime("%Y-%m-%d %H:%M:%S"))])])
            atomic_to_csv(state, K.L(st_rel))
        sync.push([idx_rel, st_rel])
        sync.drop_local(rels + out_rels)
        written += 1
        log(f"neighbour lists shard {k}: {len(ok)} chains -> Files A-E on Drive "
            f"({time.time() - t0:.0f}s; {written} written, {skipped} unchanged)")
        K.push_logs()
    comp_status = inv.assign(status=np.where(inv.complete, "complete_on_drive", "not_predicted_yet"))
    summary = summarize(cfg, K.s4, comp_status, index, PSB, contact_sha)
    sync.push([f"{PS}/probabilistic_smoothing_summary.json", f"{PS}/SCHEMA_probabilistic_smoothing.md"])
    log(f"neighbour lists: {written} shard(s) written, {skipped} unchanged; chains in outputs "
        f"{summary.get('chains_in_outputs')}")
    return index


# ----------------------------------------------------------------------------
# K-D  non-redundant functional-group contact lists (File F)
# ----------------------------------------------------------------------------

def _rhpy_options(cfg):
    return dict(exclude=cfg.get("RHPY_EXCLUDE", "residue"), fold_polar_h=cfg.get("RHPY_FOLD_POLAR_H", True),
                fold_missing_oxt=cfg.get("RHPY_FOLD_MISSING_OXT", True), termini=cfg.get("RHPY_TERMINI", True))


def _rhpy_index(K):
    idx = K.read_csv(f"{RH}/INDEX_rhpy.csv")
    return idx if idx is not None else pd.DataFrame(columns=["file", "part", "relpath", "rows", "chains",
                                                             "input_signature", "sha256", "written_at"])


def _save_rhpy_index(K, idx, new_rows, file_code, k):
    with file_lock(K.L(f"{RH}/INDEX_rhpy.csv")):
        cur = K.read_csv(f"{RH}/INDEX_rhpy.csv")
        idx = cur if cur is not None else idx
        idx = pd.concat([idx[~((idx.file == file_code) & (idx.part == k))], pd.DataFrame(new_rows)], ignore_index=True)
        idx = idx.sort_values(["file", "part"])
        atomic_to_csv(idx, K.L(f"{RH}/INDEX_rhpy.csv"))
    K.sync.push([f"{RH}/INDEX_rhpy.csv"])
    return idx


def stage_nonredundant(K, parts=None, gauss_variant=True):
    """File F from File D (pulled part by part from Drive)."""
    cfg, log, sync = K.cfg, K.log, K.sync
    sync.pull([f"{PS}/INDEX_probabilistic_smoothing.csv"])
    pidx = K.read_csv(f"{PS}/INDEX_probabilistic_smoothing.csv")
    if pidx is None or not (pidx.file == "D").any():
        raise FileNotFoundError("no File D parts on Drive yet: run stage K-C (neighbour lists) first")
    opts = _rhpy_options(cfg)
    osig = signature_of(dict(opts, v=RC.RHPY_VERSION, tables=signature_of(MT.groups_table().to_dict("list")),
                             rk=signature_of(MT.rekker_table().to_dict("list")), gauss=bool(gauss_variant)))
    ridx = _rhpy_index(K)
    remote = set(sync.lsjson(f"{RH}/{RC.FILE_F}_parts").Name)
    n_new = 0
    for r in pidx[pidx.file == "D"].sort_values("part").itertuples():
        k = int(r.part)
        if parts is not None and k not in set(parts):
            continue
        csha = pidx[(pidx.file == "C") & (pidx.part == k)].sha256
        isig = signature_of({"D": r.sha256, "C": (csha.iloc[0] if gauss_variant and len(csha) else None), "o": osig})
        out_rel = part_rel(RH, RC.FILE_F, k)
        prev = ridx[(ridx.file == "F") & (ridx.part == k)]
        if len(prev) and prev.input_signature.iloc[0] == isig and Path(out_rel).name in remote:
            continue
        d_rel = getattr(r, "relpath", None)
        d_rel = d_rel if isinstance(d_rel, str) and d_rel else part_rel(PS, FILES_PS["D"], k)
        sync.pull([d_rel], missing_ok=False)
        import pyarrow.parquet as pq
        cols = pq.read_schema(K.L(d_rel)).names
        D = pd.read_parquet(K.L(d_rel), columns=[c for c in cols if c in D_COLUMNS or c.startswith("q_bin")])
        pulled = [d_rel]
        if gauss_variant and not any(c.startswith("q_bin") for c in D.columns) and len(csha):
            c_rel = part_rel(PS, FILES_PS["C"], k)
            sync.pull([c_rel])
            if K.L(c_rel).exists():
                Cq = pd.read_parquet(K.L(c_rel))
                qc = ["pair_id"] + [c for c in Cq.columns if c.startswith("q_bin")]
                D = D.merge(Cq[qc].drop_duplicates("pair_id"), on="pair_id", how="left")
                pulled.append(c_rel)
        F = RC.nonredundant_group_lists(D, K.lengths, **opts)
        man_rel = f"{PS}/shard_manifests/shard_{k:04d}.csv"
        sync.pull([man_rel])
        man = K.read_csv(man_rel)
        chains = sorted(set(D.chain_uid) | (set(man.chain_uid) if man is not None else set()))
        cl_rel = f"{RH}/chain_lists/part_{k:04d}.csv"
        atomic_to_csv(pd.DataFrame({"chain_uid": chains}), K.L(cl_rel))
        atomic_to_parquet(F, K.L(out_rel))
        sync.push([out_rel, cl_rel])
        ridx = _save_rhpy_index(K, ridx, [dict(file="F", part=k, relpath=out_rel, rows=len(F), chains=len(chains),
                                               input_signature=isig, sha256=sha256_file(K.L(out_rel)),
                                               written_at=time.strftime("%Y-%m-%d %H:%M:%S"))], "F", k)
        sync.drop_local(pulled + [out_rel])
        n_new += 1
        log(f"File F part {k}: {len(chains)} chains, {len(F):,} (group, environment atom) rows "
            f"from {len(D):,} hard-listed pairs")
    log(f"non-redundant group lists: {n_new} part(s) written")
    return ridx


# ----------------------------------------------------------------------------
# K-E  Hpy_A, tHpy, rHpy (File G)
# ----------------------------------------------------------------------------

def load_rsa(K, rel=None):
    rel = rel or K.cfg.get("RSA_JSON", "inputs/rsa_predictions_raw.json")
    K.sync.pull([rel])
    p = K.L(rel)
    if not p.exists():
        for alt in sorted(Path("/kaggle/input").glob("**/rsa_predictions*.json")) if Path("/kaggle/input").exists() else []:
            p = alt
            break
    if not p.exists():
        raise FileNotFoundError(f"predicted RSA file {rel} not on Drive (upload rsa_predictions_raw.json to inputs/)")
    raw = json.loads(p.read_text())
    if isinstance(raw, dict):
        raw = [dict(id=k, true_pred=v) for k, v in raw.items()]
    key = next(k for k in ("true_pred", "pred", "rsa", "rsa_pred", "prediction") if k in raw[0])
    rsa = {str(x["id"]): x[key] for x in raw}
    bad = sum(1 for u, s in K.seqs.items() if u in rsa and len(rsa[u]) != len(s))
    vals = np.concatenate([np.asarray(v, float) for v in rsa.values()]) if rsa else np.empty(0)
    K.log(f"predicted RSA: {len(rsa)} chains ({sum(u in rsa for u in K.seqs)} of {len(K.seqs)} S4 chains), "
          f"{bad} length mismatches; values outside [0,1] (clipped): {(vals < 0).sum()} < 0, {(vals > 1).sum()} > 1")
    return rsa, sha256_file(p)


def stage_rhpy(K, parts=None, rsa_rel=None):
    log, sync = K.log, K.sync
    rsa, rsa_sha = load_rsa(K, rsa_rel)
    ridx = _rhpy_index(K)
    if not (ridx.file == "F").any():
        raise FileNotFoundError("no File F parts on Drive yet: run stage K-D first")
    remote = set(sync.lsjson(f"{RH}/{RC.FILE_G}_parts").Name)
    s4i = K.s4.set_index("chain_uid")
    n_new = 0
    for r in ridx[ridx.file == "F"].sort_values("part").itertuples():
        k = int(r.part)
        if parts is not None and k not in set(parts):
            continue
        isig = signature_of({"F": r.sha256, "rsa": rsa_sha, "v": RC.RHPY_VERSION, "hpys": MT.SMENV_ALLH_DAT})
        out_rel = part_rel(RH, RC.FILE_G, k)
        prev = ridx[(ridx.file == "G") & (ridx.part == k)]
        if len(prev) and prev.input_signature.iloc[0] == isig and Path(out_rel).name in remote:
            continue
        cl_rel = f"{RH}/chain_lists/part_{k:04d}.csv"
        sync.pull([r.relpath, cl_rel], missing_ok=False)
        F = pd.read_parquet(K.L(r.relpath))
        chains = pd.read_csv(K.L(cl_rel)).chain_uid
        ch = s4i.loc[[c for c in chains if c in s4i.index], ["pdb_id", "chain_id", "sequence"]].reset_index()
        G = RC.group_rhpy(F, ch, rsa)
        atomic_to_parquet(G, K.L(out_rel))
        sync.push([out_rel])
        ridx = _save_rhpy_index(K, ridx, [dict(file="G", part=k, relpath=out_rel, rows=len(G), chains=len(ch),
                                               input_signature=isig, sha256=sha256_file(K.L(out_rel)),
                                               written_at=time.strftime("%Y-%m-%d %H:%M:%S"))], "G", k)
        sync.drop_local([r.relpath, out_rel])
        n_new += 1
        miss = int((G.rsa_status != "ok").sum()) if len(G) else 0
        log(f"File G part {k}: {len(ch)} chains, {len(G):,} groups; median rHpy {G.rhpy.median():.3f}; "
            f"{miss} groups without predicted RSA")
    _write_rhpy_schema(K)
    log(f"rHpy: {n_new} part(s) written")
    return ridx


def _write_rhpy_schema(K):
    text = f"""# Predicted rHpy outputs (sequence only)

File F `{RC.FILE_F}` -- non-redundant contact list of every functional group
* one row per (functional group, environment atom); environment atoms of the group's own residue are excluded
* `weight` = max over the group's atoms of the pair weight (inner 1, strip E[w | strip]); `best_region` inner/strip
* `weight_gauss` = same with the MENV-Fortran Gaussian strip weight (exp(-10 x^2)), from the strip-bin q's
* `rekker_env` = Rekker fragmental constant of the environment atom (polar H folded, terminal patches)
* `contribution` = rekker_env * weight; `sum_pair_weights` / `contribution_redundant` = without de-duplication

File G `{RC.FILE_G}` -- one row per functional group of every chain
* `hpya` = sum of contributions (Hpy_A); `hpy_s` = solvent reference (smenv_allh.dat)
* `rsa_pred_raw` / `rsa_pred_clipped` (clipped to [0, 1]); `buried_fraction` = 1 - rsa_pred_clipped (same for every
  group of a residue)
* `thpy` = BF * hpya + (1 - BF) * hpy_s;  `rhpy` = thpy / hpy_s
* `*_gauss`, `*_redundant`: the diagnostic variants described for File F
* keys: chain_uid, res_idx0 (0-based FASTA position), res_seqpos1, group_index (1-based MENV group order), group_code

Tables used: reference_tables/ (Rekker constants, groups and Hpy_s from the MENV server data files).
"""
    p = K.L(f"{RH}/SCHEMA_rhpy.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    K.sync.push([f"{RH}/SCHEMA_rhpy.md"])


# ----------------------------------------------------------------------------
# K-F  oracle: true contacts from S4 structures (optional, evaluation only)
# ----------------------------------------------------------------------------

def stage_oracle(K, parts=None, build_missing_labels=False, rsa_rel=None):
    cfg, log, sync = K.cfg, K.log, K.sync
    rsa, rsa_sha = load_rsa(K, rsa_rel)
    ridx = _rhpy_index(K)
    opts = _rhpy_options(cfg)
    remote = set(sync.lsjson(f"{RH}/{FILE_ORACLE}_parts").Name)
    s4i = K.s4.set_index("chain_uid")
    for r in ridx[ridx.file == "F"].sort_values("part").itertuples():
        k = int(r.part)
        if parts is not None and k not in set(parts):
            continue
        cl_rel = f"{RH}/chain_lists/part_{k:04d}.csv"
        sync.pull([cl_rel])
        chains = [c for c in pd.read_csv(K.L(cl_rel)).chain_uid if c in s4i.index]
        lab_rels = [f"pdb_ground_truth/S4/{safe_name(c)}.npz" for c in chains]
        isig = signature_of({"chains": chains, "rsa": rsa_sha, "o": opts, "v": RC.RHPY_VERSION})
        out_rel = part_rel(RH, FILE_ORACLE, k)
        prev = ridx[(ridx.file == "O") & (ridx.part == k)]
        if len(prev) and prev.input_signature.iloc[0] == isig and Path(out_rel).name in remote:
            continue
        sync.pull(lab_rels)
        missing = [c for c, rel in zip(chains, lab_rels) if not K.L(rel).exists()]
        if missing and build_missing_labels:
            from . import pipeline
            log(f"oracle part {k}: building {len(missing)} missing S4 label files from RCSB structures")
            pipeline.s4_structures(dict(cfg, S4_EVAL_MAX_CHAINS=None), log, K.s4[K.s4.chain_uid.isin(missing)])
            sync.push([rel for rel in lab_rels if K.L(rel).exists()])
        frames, obs = [], {}
        for c, rel in zip(chains, lab_rels):
            if not K.L(rel).exists():
                continue
            with np.load(K.L(rel), allow_pickle=False) as z:
                lab = {key: z[key] for key in z.files}
            if str(lab.get("sequence")) != K.seqs[c]:
                continue
            frames.append(RC.oracle_pairs_from_label(lab, c))
            obs[c] = lab["observed_res"].astype(bool)
        if not frames:
            log(f"oracle part {k}: no S4 label files on Drive for these chains (run with build_missing_labels=True)")
            continue
        Dlab = pd.concat(frames, ignore_index=True)
        F = RC.nonredundant_group_lists(Dlab, K.lengths, **opts)
        ch = s4i.loc[list(obs), ["pdb_id", "chain_id", "sequence"]].reset_index()
        G = RC.group_rhpy(F, ch, rsa)
        G["residue_observed"] = [bool(obs[c][i]) for c, i in zip(G.chain_uid, G.res_idx0)]
        G = G[["chain_uid", "res_idx0", "group_index", "residue_observed", "n_env_atoms", "hpya", "hpya_gauss",
               "rhpy", "rhpy_gauss"]].rename(columns={"n_env_atoms": "n_env_atoms_oracle", "hpya": "hpya_oracle",
                                                      "hpya_gauss": "hpya_oracle_gauss", "rhpy": "rhpy_oracle",
                                                      "rhpy_gauss": "rhpy_oracle_gauss"})
        atomic_to_parquet(G, K.L(out_rel))
        sync.push([out_rel])
        ridx = _save_rhpy_index(K, ridx, [dict(file="O", part=k, relpath=out_rel, rows=len(G), chains=len(obs),
                                               input_signature=isig, sha256=sha256_file(K.L(out_rel)),
                                               written_at=time.strftime("%Y-%m-%d %H:%M:%S"))], "O", k)
        sync.drop_local(lab_rels + [out_rel])
        log(f"oracle part {k}: {len(obs)} chains with structures")
    return ridx


# ----------------------------------------------------------------------------
# K-G  compare with the actual rHpy
# ----------------------------------------------------------------------------

G_COLUMNS = ["chain_uid", "pdb_id", "chain_id", "res_idx0", "res_seqpos1", "res_aa", "group_index", "group_code",
             "n_env_atoms", "n_env_inner", "n_env_strip", "hpya", "hpya_gauss", "hpya_redundant", "hpy_s",
             "rsa_pred_raw", "rsa_pred_clipped", "buried_fraction", "thpy", "rhpy", "rhpy_gauss", "rhpy_redundant",
             "rsa_status"]


def load_predicted_groups(K, with_oracle=True):
    ridx = _rhpy_index(K)
    frames = []
    for r in ridx[ridx.file == "G"].sort_values("part").itertuples():
        K.sync.pull([r.relpath])
        g = pd.read_parquet(K.L(r.relpath))
        frames.append(g[[c for c in G_COLUMNS if c in g]])
    if not frames:
        raise FileNotFoundError("no File G parts on Drive: run stage K-E first")
    G = pd.concat(frames, ignore_index=True)
    if with_oracle and (ridx.file == "O").any():
        fo = []
        for r in ridx[ridx.file == "O"].itertuples():
            K.sync.pull([r.relpath])
            fo.append(pd.read_parquet(K.L(r.relpath)))
        O = pd.concat(fo, ignore_index=True)
        G = G.merge(O, on=["chain_uid", "res_idx0", "group_index"], how="left")
    return G


def stage_compare(K, actual_rel=None, column_map=None, n_boot=200, write_merged=True):
    """NOTE (HPC version): this original K11 loads File G of EVERY predicted chain (~30 GB for the full S4 set).
    The HPC driver uses rhpy_hpc.compare_lowmem.stage_compare_lowmem instead, which reads only the evaluation
    chains and writes the same outputs."""
    from . import actual_rhpy as AR
    from . import rhpy_compare as RCMP
    cfg, log, sync = K.cfg, K.log, K.sync
    actual_rel = actual_rel or cfg.get("ACTUAL_RHPY_PATH", "inputs/actual_rhpy")
    ls_parent = sync.lsjson(str(Path(actual_rel).parent))
    is_dir = bool(len(ls_parent)) and bool(ls_parent[ls_parent.Name == Path(actual_rel).name].IsDir.any())
    if is_dir:
        sync.pull_dir(actual_rel)
    else:
        sync.pull([actual_rel])
    if not K.L(actual_rel).exists():
        raise FileNotFoundError(f"actual rHpy not found on Drive at {actual_rel} (set ACTUAL_RHPY_PATH)")
    G = load_predicted_groups(K)
    A = AR.load_actual(K.L(actual_rel), column_map or cfg.get("ACTUAL_RHPY_COLUMNS"),
                       entries=set(G.chain_uid), log=log)
    A_al, ainfo = AR.align_all(A, K.seqs, log)
    out = K.L(CMP)
    out.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(ainfo, out / "actual_alignment_per_chain.csv")
    m = RCMP.merge_predicted_actual(G, A_al)
    if m.empty:
        raise ValueError("no functional group matched between predicted and actual rHpy -- check "
                         "rhpy_comparison/actual_alignment_per_chain.csv and ACTUAL_RHPY_COLUMNS")
    res, m2 = RCMP.compare(m, n_boot=n_boot, seed=cfg["SEED"], log=log)
    rels = []
    for name, df in res.items():
        if isinstance(df, pd.DataFrame):
            rel = f"{CMP}/{name}.csv"
            atomic_to_csv(df, K.L(rel))
            rels.append(rel)
    summ = dict(res["summary"], groups_predicted=int(len(G)), chains_predicted=int(G.chain_uid.nunique()),
                actual_rows=int(len(A)), actual_rows_aligned=int(len(A_al)),
                strip_weight="cubic switching function E[w | strip] (selected S2 method); *_gauss = MENV Gaussian",
                bf="1 - predicted RSA clipped to [0, 1]", hpys="smenv_allh.dat (MENV server)",
                created=time.strftime("%Y-%m-%d %H:%M:%S"))
    summ.update(_group_count_check(K, G))
    atomic_write_json(K.L(f"{CMP}/SCORE_SUMMARY.json"), summ)
    rels.append(f"{CMP}/SCORE_SUMMARY.json")
    if write_merged:
        atomic_to_parquet(m2, K.L(f"{CMP}/merged_predicted_vs_actual.parquet"))
        rels.append(f"{CMP}/merged_predicted_vs_actual.parquet")
    figs = RCMP.figures(m2, K.L("figures/rhpy_comparison"), log)
    rels += [sync.rel(f) for f in figs] + [sync.rel(Path(f).with_suffix(".pdf")) for f in figs
                                           if Path(f).with_suffix(".pdf").exists()]
    rels.append(f"{CMP}/actual_alignment_per_chain.csv")
    sync.push(rels)
    K.push_logs()
    return res, m2


def _group_count_check(K, G):
    """Compare the number of groups we enumerate with n_groups of menv_run_summary.csv (if on Drive)."""
    p = K.L("inputs/menv_run_summary.csv")
    if not p.exists():
        cands = sorted(K.L("inputs").glob("*menv_run_summary*.csv"))
        if not cands:
            return {}
        p = cands[0]
    s = pd.read_csv(p)
    s = s[(s.status == "ok") & (s.n_residues_structure == s.fasta_length)
          & (s.fasta_identity_over_mapped >= 0.999)] if "status" in s else s
    s = s[s.entry.isin(K.seqs)]
    if s.empty:
        return {}
    ours = s.entry.map(lambda e: MT.n_groups(K.seqs[e]))
    agree = float((ours == s.n_groups).mean())
    K.log(f"group-count check vs menv_run_summary.csv: {agree:.1%} of {len(s)} fully mapped chains have the same "
          f"number of functional groups")
    return dict(group_count_agreement_with_menv_run_summary=agree, group_count_chains_checked=int(len(s)))
