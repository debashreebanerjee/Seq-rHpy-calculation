"""Stage functions (each idempotent and resumable).  Order:

  prepare_s2 -> load_s4 -> leakage_and_split -> s4_structures (eval only)
  -> train_pass (ESM, S2 fit+calib) -> fit_models -> validation_pass (ESM, S2 val)
  -> select_and_freeze -> [predict.py] s4_predict -> [evaluate.py] s4_evaluate -> [export.py]

S4 never enters any stage before select_and_freeze except (i) PDB-ID / exact-
sequence leakage removal FROM S2 and (ii) the similarity audit (annotation only).
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import atomfeat, datasets
from .atomfeat import enumerate_atom_pairs_for_residue_pairs, intra_residue_atom_pairs
from .chemistry import build_chain_atom_table, n_inter_residue_atom_pairs
from .config import P
from .io_utils import (atomic_savez, atomic_to_csv, atomic_write_json, load_npz_checked, read_json, safe_name,
                       signature_of, stage_timer)
from .models import (AtomCondModel, CumulativeCalibrator, ResidueCumModel, candidate_threshold, class_weights,
                     combine_hierarchical, fit_binary, fit_multiclass, fit_pca)
from .sampling import (all_residue_pairs, atom_pair_distance_lookup, build_chain_samples, classes_from_distance,
                       label_atom_index)
from .switching import switching_weight

RES_MODELS = ("A", "B", "C")           # A = original, B = improved binary pair, C = multiclass
ATOM_MODELS = ("D1", "D2", "D2cum", "D792c")
SIMPLICITY_RES = ("A", "B", "C")
SIMPLICITY_ATOM = ("D0", "D1", "D2", "D2cum", "D792c")
SIMPLICITY_SMOOTH = ("A", "B", "C", "D")


# ============================================================================
# Datasets
# ============================================================================

def prepare_s2(cfg, log, menv_docx, s4_df):
    out_csv = P(cfg, "datasets", "s2_chain_audit.csv")
    ids, rep = datasets.recover_s2_ids(P(cfg, "inputs"), menv_docx, log)
    log(f"S2 identifiers recovered: {len(ids)} from {rep['source']}")
    s4_pdbs = set(s4_df.pdb_id.dropna())
    overlap = [i for i in ids if i in s4_pdbs]
    ids_kept = [i for i in ids if i not in s4_pdbs]
    if cfg["S2_MAX_PDBS"]:
        ids_kept = ids_kept[: cfg["S2_MAX_PDBS"]]
    atomic_write_json(P(cfg, "datasets", "s2_id_recovery.json"),
                      dict(report=rep, n_ids=len(ids), s2_pdb_ids_also_in_s4_fasta=overlap,
                           n_used=len(ids_kept), run_mode=cfg["RUN_MODE"]))
    sdir = P(cfg, "pdb_ground_truth", "structures")
    dl = datasets.download_many(ids_kept, sdir, cfg["S2_DOWNLOAD_WORKERS"], log)
    dl_df = pd.DataFrame([dict(pdb_id=k, file=str(v[0]) if v[0] else "", download_status=v[1]) for k, v in dl.items()])
    atomic_to_csv(dl_df, P(cfg, "datasets", "s2_download_status.csv"))
    sig = signature_of({"labels": cfg["SCHEMA_VERSION"], "r": [cfg["R_INNER"], cfg["R_OUTER"]], "ds": "S2"})
    rows = datasets.build_labels("S2", {i: None for i in ids_kept}, sdir, P(cfg, "pdb_ground_truth", "S2"),
                                 P(cfg, "pdb_ground_truth", "S2_status"), sig, cfg["MIN_CHAIN_LENGTH"], log,
                                 workers=cfg.get("LABEL_WORKERS", 2))
    atomic_to_csv(rows, out_csv)
    ok = rows[rows.status == "ok"].copy()
    log(f"S2: {rows.pdb_id.nunique()} entries, {len(ok)} usable protein chains; statuses: "
        f"{rows.status.value_counts().to_dict()}")
    return ok


def load_s4(cfg, log, fasta_path):
    df = datasets.load_s4_fasta(fasta_path)
    atomic_to_csv(df, P(cfg, "datasets", "s4_chains.csv"))
    log(f"S4 FASTA: {len(df)} chain records, {df.pdb_id.nunique()} PDB entries, "
        f"{int((df.length > cfg['ESM_MAX_RESIDUES']).sum())} longer than {cfg['ESM_MAX_RESIDUES']}, "
        f"{int((df.length < cfg['MIN_CHAIN_LENGTH']).sum())} shorter than {cfg['MIN_CHAIN_LENGTH']}, "
        f"{int((~df.canonical).sum())} with non-canonical letters")
    return df


def split_sha_of(split):
    import hashlib
    return hashlib.sha256(split[["chain_uid", "split"]].sort_values("chain_uid")
                          .to_csv(index=False).encode()).hexdigest()[:16]


def sync_split_signature(cfg, log=print):
    """If a split from an earlier session exists on Drive, fold it into RUN_SIGNATURE now,
    so cells run after a runtime restart see the same signature as leakage_and_split sets."""
    f = P(cfg, "datasets", "s2_split.csv")
    cfg.setdefault("RUN_SIGNATURE_BASE", cfg["RUN_SIGNATURE"])
    if f.exists():
        sha = split_sha_of(pd.read_csv(f))
        cfg["SPLIT_SHA"] = sha
        cfg["RUN_SIGNATURE"] = signature_of({"base": cfg["RUN_SIGNATURE_BASE"], "split": sha})
        log(f"existing S2 split found (sha {sha}); run signature -> {cfg['RUN_SIGNATURE']}")
    return cfg["RUN_SIGNATURE"]


def leakage_and_split(cfg, log, s2_ok, s4):
    frozen = P(cfg, "models", "final", "frozen_bundle.joblib")
    split_csv = P(cfg, "datasets", "s2_split.csv")
    if frozen.exists() and split_csv.exists() and not cfg.get("OVERWRITE"):
        # The models are frozen: the split they were trained with must never change afterwards
        # (re-clustering, e.g. now with MMseqs2 instead of the k-mer fallback, could move chains
        # between fit / calibration / validation and leak validation data into training).
        split = pd.read_csv(split_csv)
        audit = read_json(P(cfg, "datasets", "leakage_audit.json"), {}) or {}
        audit["split_reused_because_models_are_frozen"] = True
        log(f"S2 split REUSED unchanged (models are frozen): {split.split.value_counts().to_dict()}")
        return split, audit
    audit = {}
    s2 = s2_ok.copy().sort_values(["pdb_id", "chain_id"]).reset_index(drop=True)
    audit["s2_usable_chains"] = len(s2)
    s4_pdbs, s4_seqs = set(s4.pdb_id.dropna()), set(s4.sequence)
    bad_pdb = s2.pdb_id.isin(s4_pdbs)
    audit["s2_chains_removed_pdb_in_s4"] = int(bad_pdb.sum())
    s2 = s2[~bad_pdb]
    bad_seq = s2.sequence.isin(s4_seqs)
    audit["s2_chains_removed_exact_sequence_in_s4"] = int(bad_seq.sum())
    removed = s2[bad_seq][["chain_uid", "pdb_id", "chain_id"]].assign(reason="exact_sequence_in_S4")
    s2 = s2[~bad_seq]
    too_long = s2.reference_length > cfg["TRAIN_MAX_CHAIN_LENGTH"]
    audit["s2_chains_removed_longer_than_esm_limit"] = int(too_long.sum())
    removed = pd.concat([removed, s2[too_long][["chain_uid", "pdb_id", "chain_id"]].assign(reason="too_long_for_training")])
    s2 = s2[~too_long]
    if cfg["S2_DEDUP_EXACT_SEQUENCES"]:
        dup = s2.duplicated("sequence", keep="first")
        audit["s2_exact_duplicate_sequences_removed"] = int(dup.sum())
        removed = pd.concat([removed, s2[dup][["chain_uid", "pdb_id", "chain_id"]].assign(reason="duplicate_sequence_within_S2")])
        s2 = s2[~dup]
    s2 = s2.reset_index(drop=True)
    # ---- similarity clustering and S4 audit ----
    items = list(zip(s2.chain_uid, s2.sequence))
    s4_items = list(zip(s4.chain_uid, s4.sequence))
    method = "none"
    exe = datasets.ensure_mmseqs(cache_dir=P(cfg, "checkpoints", "bin"), log=log) if cfg["USE_MMSEQS"] else None
    if exe:
        try:
            clu = datasets.mmseqs_cluster(exe, items, P(cfg, "checkpoints", "mmseqs_s2"), cfg["MMSEQS_MIN_SEQ_ID"],
                                          cfg["MMSEQS_COVERAGE"], threads=cfg.get("MMSEQS_THREADS"), log=log)
            hits = datasets.mmseqs_best_hits(exe, s4_items, items, P(cfg, "checkpoints", "mmseqs_s4"),
                                             cfg["MMSEQS_MIN_SEQ_ID"], cfg["MMSEQS_COVERAGE"],
                                             threads=cfg.get("MMSEQS_THREADS"), log=log)
            method = (f"mmseqs2 {datasets.MMSEQS_INFO.get('version', '?')} (min-seq-id {cfg['MMSEQS_MIN_SEQ_ID']}, "
                      f"coverage {cfg['MMSEQS_COVERAGE']}, cov-mode 0)")
        except Exception as exc:
            log(f"MMseqs2 RUN failed -- full message below.\n{exc}")
            exe = None
    if cfg["USE_MMSEQS"] and not exe:
        if cfg.get("MMSEQS_REQUIRED"):
            raise RuntimeError("MMseqs2 unavailable and MMSEQS_REQUIRED=True (see the log above for every attempt)")
        log("WARNING: MMseqs2 unavailable -> APPROXIMATE k-mer clustering is used for the S2 split and the S4 "
            "similarity audit. Leakage control is weaker; this is recorded in leakage_audit.json. "
            "Set MMSEQS_REQUIRED=True to stop instead.")
    if not exe:
        clu = datasets.kmer_cluster(items, k=5, min_shared=0.5) if len(items) <= 20000 else {n: n for n, _ in items}
        best = datasets.kmer_similarity(s4_items, items, k=5, min_shared=0.3)
        hits = pd.DataFrame([dict(query=q, target=t, fident=f) for q, (t, f) in best.items()],
                            columns=["query", "target", "fident"])
        method = "APPROXIMATE k-mer (k=5) shared fraction; not an alignment identity"
    audit["mmseqs2_install"] = {k: v for k, v in datasets.MMSEQS_INFO.items()}
    s2["seq_cluster"] = s2.chain_uid.map(clu).fillna(s2.chain_uid)
    audit["similarity_method"] = method
    split = datasets.grouped_split(s2, ["pdb_id", "seq_cluster"],
                                   {"validation": cfg["VAL_FRACTION"], "calibration": cfg["CALIB_FRACTION"],
                                    "fit": 1 - cfg["VAL_FRACTION"] - cfg["CALIB_FRACTION"]}, cfg["SEED"])
    if cfg["S2_MAX_CHAINS_PER_SPLIT"]:
        parts = []
        for name, g in split.groupby("split"):
            cap = cfg["S2_MAX_CHAINS_PER_SPLIT"] if name != "calibration" else max(4, cfg["S2_MAX_CHAINS_PER_SPLIT"] // 2)
            parts.append(g.sample(n=min(len(g), cap), random_state=cfg["SEED"]))
        split = pd.concat(parts).sort_values(["split", "pdb_id", "chain_id"]).reset_index(drop=True)
    # ---- leakage assertions ----
    checks = {}
    for a in ("fit", "calibration", "validation"):
        for b in ("fit", "calibration", "validation"):
            if a < b:
                A, B = split[split.split == a], split[split.split == b]
                checks[f"pdb_overlap_{a}_{b}"] = len(set(A.pdb_id) & set(B.pdb_id))
                checks[f"exact_sequence_overlap_{a}_{b}"] = len(set(A.sequence) & set(B.sequence))
                checks[f"cluster_overlap_{a}_{b}"] = len(set(A.seq_cluster) & set(B.seq_cluster))
    checks["pdb_overlap_s2_s4"] = len(set(split.pdb_id) & s4_pdbs)
    checks["exact_sequence_overlap_s2_s4"] = len(set(split.sequence) & s4_seqs)
    for k, v in checks.items():
        if (k.startswith("pdb_overlap") or k.startswith("exact_sequence")) and v:
            raise RuntimeError(f"LEAKAGE CHECK FAILED: {k} = {v}")
    audit["checks"] = checks
    audit["split_counts"] = split.groupby("split").agg(chains=("chain_uid", "size"), pdbs=("pdb_id", "nunique")).to_dict()
    # ---- S4 similarity annotation (never used for fitting/selection) ----
    fitset = set(split[split.split == "fit"].chain_uid)
    simrows = s4[["record_index", "chain_uid"]].copy()
    hmap = hits.set_index("query") if len(hits) else pd.DataFrame(columns=["target", "fident"])
    simrows["best_s2_hit"] = simrows.chain_uid.map(hmap["target"]) if len(hits) else None
    simrows["best_s2_identity"] = simrows.chain_uid.map(hmap["fident"]).fillna(0.0) if len(hits) else 0.0
    simrows["best_hit_in_s2_fit"] = simrows.best_s2_hit.isin(fitset) if len(hits) else False
    simrows["similarity_bin"] = pd.cut(simrows.best_s2_identity, [-1, 0.3, 0.5, 0.7, 0.9, 1.01],
                                       labels=["<30%/no hit", "30-50%", "50-70%", "70-90%", ">=90%"]).astype(str)
    simrows["similarity_method"] = method
    atomic_to_csv(simrows, P(cfg, "datasets", "s4_similarity_to_s2.csv"))
    audit["s4_similarity_bins"] = simrows.similarity_bin.value_counts().to_dict()
    # Every later checkpoint is keyed on RUN_SIGNATURE: fold the split CONTENT into it, so a
    # changed split (e.g. MMseqs2 now works where the k-mer fallback was used before)
    # automatically invalidates training samples, models and validation files built on the old split.
    split_sha = split_sha_of(split)
    cfg.setdefault("RUN_SIGNATURE_BASE", cfg["RUN_SIGNATURE"])
    cfg["SPLIT_SHA"] = split_sha
    cfg["RUN_SIGNATURE"] = signature_of({"base": cfg["RUN_SIGNATURE_BASE"], "split": split_sha})
    audit["split_sha256_16"] = split_sha
    audit["run_signature_after_split"] = cfg["RUN_SIGNATURE"]
    atomic_to_csv(split, P(cfg, "datasets", "s2_split.csv"))
    atomic_to_csv(removed, P(cfg, "datasets", "s2_removed_chains.csv"))
    atomic_write_json(P(cfg, "datasets", "leakage_audit.json"), audit)
    log(f"S2 split: {split.split.value_counts().to_dict()} | similarity: {method} | split sha {split_sha} | "
        f"run signature -> {cfg['RUN_SIGNATURE']}")
    return split, audit


def s4_structures(cfg, log, s4):
    """Download S4 structures and build EVALUATION labels (never used by inference)."""
    eligible = s4[s4.pdb_id.notna()]
    if cfg["S4_EVAL_MAX_CHAINS"]:
        eligible = eligible.head(cfg["S4_EVAL_MAX_CHAINS"])
    entries = {}
    for r in eligible.itertuples():
        entries.setdefault(r.pdb_id, {})[r.chain_id] = r.sequence
    sdir = P(cfg, "pdb_ground_truth", "structures")
    dl = datasets.download_many(list(entries), sdir, cfg["S2_DOWNLOAD_WORKERS"], log)
    sig = signature_of({"labels": cfg["SCHEMA_VERSION"], "r": [cfg["R_INNER"], cfg["R_OUTER"]], "ds": "S4"})
    rows = datasets.build_labels("S4", entries, sdir, P(cfg, "pdb_ground_truth", "S4"),
                                 P(cfg, "pdb_ground_truth", "S4_status"), sig, 1, log,
                                 workers=cfg.get("LABEL_WORKERS", 2))
    rows["download_status"] = rows.pdb_id.map({k: v[1] for k, v in dl.items()})
    atomic_to_csv(rows, P(cfg, "s4_test_results", "s4_structure_mapping_audit.csv"))
    log(f"S4 evaluation labels: {rows.status.value_counts().to_dict()}")
    return rows


def label_path(cfg, dataset, chain_uid):
    return P(cfg, "pdb_ground_truth", dataset, f"{safe_name(chain_uid)}.npz")


# ============================================================================
# Training pass (ESM on S2 fit + calibration chains)
# ============================================================================

def train_pass(cfg, log, extractor, split):
    fit = split[split.split == "fit"].reset_index(drop=True)
    cal = split[split.split == "calibration"].reset_index(drop=True)
    shard_dir = P(cfg, "esm_features", "train_samples")
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_fit = max(1, len(fit))
    a_quota = max(1, cfg["A_MAX_TRAIN_SAMPLES"] // n_fit)
    cfg["_MAIN_PER_CHAIN_BUDGET"] = max(50, cfg["MAIN_MAX_TOTAL_ROWS"] // n_fit)
    u792_fit = set(fit.chain_uid.iloc[: cfg["U792_MAX_CHAINS"]])
    u792_cal = set(cal.chain_uid.iloc[: max(1, cfg["U792_MAX_CHAINS"] // 4)])
    sig = signature_of({k: cfg[k] for k in ("RUN_SIGNATURE",)} | {"a_quota": a_quota})
    from .io_utils import npz_member
    from .resume import guard
    pending = sum(1 for role, table in (("fit", fit), ("calib", cal)) for r in table.itertuples()
                  if npz_member(shard_dir / f"{role}_{safe_name(r.chain_uid)}.npz", "signature") != sig)
    if pending:
        guard(cfg, "train_pass")
    done = fail = reused = 0
    a_rows = 0
    t0 = time.time()
    status = []
    for role, table in (("fit", fit), ("calib", cal)):
        for k, r in enumerate(table.itertuples()):
            out = shard_dir / f"{role}_{safe_name(r.chain_uid)}.npz"
            if npz_member(out, "signature") == sig:          # signature only: no large array reads on resume
                reused += 1
                try:
                    with np.load(out, allow_pickle=False) as z:
                        a_rows += len(z["A_cls"]) if "A_cls" in z.files else 0
                except Exception:
                    pass
                status.append(dict(chain_uid=r.chain_uid, role=role, status="reused"))
                continue
            try:
                lab = load_npz_checked(label_path(cfg, "S2", r.chain_uid))
                if lab is None or str(lab["sequence"]) != r.sequence:
                    raise RuntimeError("label file missing or sequence mismatch")
                rng = np.random.default_rng(np.random.SeedSequence([cfg["SEED"], 1 if role == "fit" else 2, k]))
                maps = extractor.maps(r.sequence)
                samp = build_chain_samples(lab, maps, extractor, cfg, role, rng, a_quota,
                                           cfg["A_MAX_TRAIN_SAMPLES"] - a_rows,
                                           do_792u=(r.chain_uid in (u792_fit if role == "fit" else u792_cal)))
                del maps
                a_rows += len(samp.get("A_cls", []))
                samp["signature"] = np.asarray(sig)
                samp["chain_uid"] = np.asarray(r.chain_uid)
                samp["pdb_id"] = np.asarray(r.pdb_id)
                atomic_savez(out, compressed=False, **samp)
                done += 1
                status.append(dict(chain_uid=r.chain_uid, role=role, status="ok"))
            except Exception as exc:
                fail += 1
                status.append(dict(chain_uid=r.chain_uid, role=role, status=f"failed:{type(exc).__name__}:{exc}"))
                log(f"train_pass FAILED {r.chain_uid}: {exc}")
            if (done + reused) % 50 == 0:
                log(f"train_pass {role}: {k + 1}/{len(table)} | new {done} reused {reused} failed {fail} | "
                    f"{time.time() - t0:.0f}s")
            _cuda_empty()
    atomic_to_csv(pd.DataFrame(status), P(cfg, "esm_features", "train_pass_status.csv"))
    log(f"train_pass complete: new {done}, reused {reused}, failed {fail}")
    return sig


def _cuda_empty():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _concat_shards(shard_dir, role, keys):
    acc = {k: [] for k in keys}
    groups = []
    for f in sorted(Path(shard_dir).glob(f"{role}_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            first = keys[0]
            if first not in z.files:
                continue
            n = len(z[first])
            for k in keys:
                acc[k].append(z[k])
            groups.append(np.full(n, str(z["pdb_id"]), dtype="U8"))
    if not groups:
        return None
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out["pdb"] = np.concatenate(groups)
    return out


def _concat_atom(shard_dir, role, prefix):
    """Concatenate atom-conditional rows; re-index res_row into the global residue array."""
    res_keys = ("resX", "res_sep", "res_pi", "res_cls")
    row_keys = ("res_row", "ra_i", "ra_j", "cls", "d", "w", "pi_atom")
    R = {k: [] for k in res_keys}
    A = {k: [] for k in row_keys}
    offset = 0
    for f in sorted(Path(shard_dir).glob(f"{role}_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            if f"{prefix}_resX" not in z.files:
                continue
            for k in res_keys:
                R[k].append(z[f"{prefix}_{k}"])
            for k in row_keys:
                v = z[f"{prefix}_{k}"]
                A[k].append(v + offset if k == "res_row" else v)
            offset += len(z[f"{prefix}_resX"])
    if not R["resX"]:
        return None, None
    return {k: np.concatenate(v) for k, v in R.items()}, {k: np.concatenate(v) for k, v in A.items()}


# ============================================================================
# Model fitting
# ============================================================================

def _report_update(cfg, **kv):
    path = P(cfg, "models", "candidates", "fit_report.json")
    rep = read_json(path, {}) or {}
    rep.update(kv)
    rep["run_signature"] = cfg["RUN_SIGNATURE"]
    atomic_write_json(path, rep)
    return rep


def _stage_done(cfg, key, files):
    rep = read_json(P(cfg, "models", "candidates", "fit_report.json"), {}) or {}
    ok = rep.get("stages_done", {}).get(key) == cfg["RUN_SIGNATURE"] and all(Path(f).exists() for f in files)
    ok = ok and not cfg.get("OVERWRITE")
    if not ok:
        from .resume import guard
        guard(cfg, key)
    return ok


def _mark_done(cfg, key):
    rep = read_json(P(cfg, "models", "candidates", "fit_report.json"), {}) or {}
    sd = rep.get("stages_done", {})
    sd[key] = cfg["RUN_SIGNATURE"]
    _report_update(cfg, stages_done=sd)


def _residue_samples(cfg):
    sd = P(cfg, "esm_features", "train_samples")
    A = _concat_shards(sd, "fit", ["A_X", "A_cls", "A_sep"])
    K = _concat_shards(sd, "calib", ["K_X", "K_cls", "K_sep", "K_pi"])
    M = _concat_shards(sd, "fit", ["M_X", "M_cls", "M_sep", "M_pi"])
    if A is None or K is None or M is None:
        raise RuntimeError("Training samples missing; run train_pass first")
    return A, K, M


def fit_baseline_a(cfg, log):
    """Baseline A: verbatim original LightGBM recipe on the original sampling protocol."""
    from sklearn.metrics import average_precision_score
    mdir = P(cfg, "models", "candidates")
    mdir.mkdir(parents=True, exist_ok=True)
    seed, nj = cfg["SEED"], cfg["N_JOBS"]
    A, K, _ = _residue_samples(cfg)
    XK = K["K_X"].astype(np.float32)
    wK = 1.0 / K["K_pi"].astype(np.float64)
    if _stage_done(cfg, "baseline_A", [mdir / "res_A.joblib"]):
        modA = joblib.load(mdir / "res_A.joblib")
        log("Baseline A already fitted for this configuration (reused)")
    else:
        y25 = (A["A_cls"] == 1).astype(int)
        y45 = (A["A_cls"] >= 1).astype(int)
        pA = cfg["LGBM_BASELINE_A"]
        log(f"Baseline A: {len(y25)} rows, prevalence {y25.mean():.4f} (original sampling)")
        a25 = fit_binary(A["A_X"], y25, None, pA, seed, nj, spw=(y25 == 0).sum() / max(1, y25.sum()))
        a45 = fit_binary(A["A_X"], y45, None, pA, seed, nj, spw=(y45 == 0).sum() / max(1, y45.sum()))
        modA = ResidueCumModel("A", "binary_pair", a25, a45, description="original 660-feature LightGBM, original "
                               "hyperparameters/sampling (scale_pos_weight on 5:1 sample); 4.75 model = same recipe")
        modA.calibrator = CumulativeCalibrator().fit(*modA.raw(XK), K["K_cls"], wK)
        joblib.dump(modA, mdir / "res_A.joblib")
        _report_update(cfg, sample_rows_A=int(len(y25)), sample_prevalence_A=float(y25.mean()))
        _mark_done(cfg, "baseline_A")
    r25, r45 = modA.raw(XK)
    from .metrics import binary_report
    rep = [dict(binary_report(K["K_cls"] == 1, r25, wK, name="calibration_fold_le_4p55_raw"), model="A"),
           dict(binary_report(K["K_cls"] >= 1, r45, wK, name="calibration_fold_le_4p75_raw"), model="A")]
    return pd.DataFrame(rep)


def fit_residue_improved(cfg, log):
    """Model B (improved binary pair, calibration-fold-selected) and Model C (3-class)."""
    from sklearn.metrics import average_precision_score
    mdir = P(cfg, "models", "candidates")
    seed, nj, es = cfg["SEED"], cfg["N_JOBS"], cfg["EARLY_STOPPING_ROUNDS"]
    files = [mdir / "res_B.joblib", mdir / "res_C.joblib", mdir / "pca.joblib"]
    if _stage_done(cfg, "residue_BC", files):
        log("Models B, C and PCA already fitted (reused)")
        return read_json(mdir / "fit_report.json")
    _, K, M = _residue_samples(cfg)
    XK = K["K_X"].astype(np.float32)
    wK = 1.0 / K["K_pi"].astype(np.float64)
    XM = M["M_X"].astype(np.float32)
    wM = 1.0 / M["M_pi"].astype(np.float64)
    best, grid_rows = None, []
    for gi, params in enumerate(cfg["LGBM_B_GRID"]):
        for scheme in cfg["B_WEIGHTING"]:
            ms = {}
            for cut, ylab, yk in (("25", M["M_cls"] == 1, K["K_cls"] == 1), ("45", M["M_cls"] >= 1, K["K_cls"] >= 1)):
                w = class_weights(ylab.astype(int), wM, scheme)
                ms[cut] = fit_binary(XM, ylab.astype(int), w, params, seed, nj, XK, yk.astype(int), wK, es)
            cand = ResidueCumModel("B", "binary_pair", ms["25"], ms["45"])
            c25, c45 = cand.raw(XK)
            ap25 = average_precision_score(K["K_cls"] == 1, c25, sample_weight=wK)
            ap45 = average_precision_score(K["K_cls"] >= 1, c45, sample_weight=wK)
            score = 0.5 * (ap25 + ap45)
            grid_rows.append(dict(grid_index=gi, weighting=scheme, calib_ap25=ap25, calib_ap45=ap45, score=score,
                                  best_iter_25=ms["25"].best_iteration_, best_iter_45=ms["45"].best_iteration_,
                                  **{f"param_{k}": v for k, v in params.items()}))
            if best is None or score > best[0]:
                best = (score, cand, gi, scheme)
    modB = best[1]
    modB.description = f"660-feature LightGBM pair, grid {best[2]}, weighting '{best[3]}', early stopping and " \
                       f"hyperparameters selected on the S2 calibration fold"
    modB.calibrator = CumulativeCalibrator().fit(*modB.raw(XK), K["K_cls"], wK)
    joblib.dump(modB, mdir / "res_B.joblib")
    atomic_to_csv(pd.DataFrame(grid_rows), P(cfg, "validation_results", "model_B_calibration_fold_grid.csv"))
    wC = class_weights(M["M_cls"].astype(int), wM, "sqrt_balanced")
    mc = fit_multiclass(XM, M["M_cls"].astype(int), wC, cfg["LGBM_MULTI"], seed, nj, XK, K["K_cls"].astype(int), wK, es)
    modC = ResidueCumModel("C", "multiclass", multi=mc, description="3-class (outside/inner/transition) LightGBM, "
                           "sqrt-balanced class weights; coherent by construction")
    modC.calibrator = CumulativeCalibrator().fit(*modC.raw(XK), K["K_cls"], wK)
    joblib.dump(modC, mdir / "res_C.joblib")
    modA = joblib.load(mdir / "res_A.joblib")
    tau = {}
    for m in (modA, modB, modC):
        _, c45 = m.calibrated(XK)
        tau[m.name] = candidate_threshold(c45, K["K_cls"], wK, cfg["CAND_RECALL_TARGET"])
    log(f"Residue models fitted. Candidate thresholds (recall {cfg['CAND_RECALL_TARGET']}): {tau}")
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(XM), size=min(len(XM), 200_000), replace=False)
    pca = fit_pca(XM[sub], cfg["N_PCA"], seed)
    joblib.dump(pca, mdir / "pca.joblib")
    rep = _report_update(cfg, candidate_thresholds_calibration_fold=tau,
                         pca_explained_variance=float(pca.explained_variance_ratio_.sum()),
                         sample_rows=dict(main=int(len(M["M_cls"])), calib=int(len(K["K_cls"]))),
                         raw_coherence_violation_fraction_B=modB.raw_violation_fraction)
    _mark_done(cfg, "residue_BC")
    return rep


def _atom_samples(cfg):
    sd = P(cfg, "esm_features", "train_samples")
    R, AR = _concat_atom(sd, "fit", "AC")
    RK, AK = _concat_atom(sd, "calib", "AK")
    if R is None or RK is None:
        raise RuntimeError("No atom-conditional samples")
    rng = np.random.default_rng(cfg["SEED"] + 11)
    n = len(AR["cls"])
    if n > cfg["ATOM_TRAIN_MAX_ROWS"]:
        keep = np.sort(rng.choice(n, size=cfg["ATOM_TRAIN_MAX_ROWS"], replace=False))
        AR = {k: v[keep] for k, v in AR.items()}
    pca = joblib.load(P(cfg, "models", "candidates", "pca.joblib"))
    ctx = dict(R=R, AR=AR, RK=RK, AK=AK, pca=pca, rng=rng,
               w_nat=1.0 / (R["res_pi"][AR["res_row"]].astype(np.float64) * AR["pi_atom"].astype(np.float64)),
               w_natK=1.0 / (RK["res_pi"][AK["res_row"]].astype(np.float64) * AK["pi_atom"].astype(np.float64)),
               sep=R["res_sep"][AR["res_row"]], sepK=RK["res_sep"][AK["res_row"]],
               pcs=pca.transform(R["resX"].astype(np.float32)), pcsK=pca.transform(RK["resX"].astype(np.float32)))
    return ctx


def _atom_feats(layout, ar, rr, s, pc):
    if layout == "D1":
        return atomfeat.d1_features(ar["ra_i"], ar["ra_j"], s)
    if layout == "D2":
        return atomfeat.d2_features(ar["ra_i"], ar["ra_j"], s, pc[ar["res_row"]])
    return atomfeat.d792_features(rr["resX"][ar["res_row"]].astype(np.float32), ar["ra_i"], ar["ra_j"])


def fit_atom_models(cfg, log):
    mdir = P(cfg, "models", "candidates")
    seed, nj, es = cfg["SEED"], cfg["N_JOBS"], cfg["EARLY_STOPPING_ROUNDS"]
    files = [mdir / f"atom_{m}.joblib" for m in ATOM_MODELS] + [mdir / "atom_U792.joblib"]
    if _stage_done(cfg, "atom_models", files):
        log("Atom models already fitted (reused)")
        return read_json(mdir / "fit_report.json")
    c = _atom_samples(cfg)
    AR, AK, R, RK, rng = c["AR"], c["AK"], c["R"], c["RK"], c["rng"]
    wtrain = class_weights(AR["cls"].astype(int), c["w_nat"], "sqrt_balanced")
    dims = {}
    for name, layout, kind in (("D1", "D1", "multiclass"), ("D2", "D2", "multiclass"),
                               ("D2cum", "D2", "binary_pair"), ("D792c", "D792", "multiclass")):
        sel = np.arange(len(AR["cls"]))
        if layout == "D792" and len(sel) > cfg["ATOM792_TRAIN_MAX_ROWS"]:
            sel = np.sort(rng.choice(len(sel), size=cfg["ATOM792_TRAIN_MAX_ROWS"], replace=False))
        ars = {k: v[sel] for k, v in AR.items()}
        F = _atom_feats(layout, ars, R, c["sep"][sel], c["pcs"])
        FK = _atom_feats(layout, AK, RK, c["sepK"], c["pcsK"])
        cat = atomfeat.categorical_indices(layout) or "auto"
        if kind == "multiclass":
            m = fit_multiclass(F, ars["cls"].astype(int), wtrain[sel], cfg["LGBM_ATOM"], seed, nj, FK,
                               AK["cls"].astype(int), c["w_natK"], es, categorical=cat)
            am = AtomCondModel(name, layout, kind, multi=m, pca=c["pca"] if layout == "D2" else None)
        else:
            ms = {}
            for cut, f in (("25", lambda z: z == 1), ("45", lambda z: z >= 1)):
                yy = f(ars["cls"]).astype(int)
                ms[cut] = fit_binary(F, yy, class_weights(yy, c["w_nat"][sel], "sqrt_balanced"), cfg["LGBM_ATOM"], seed,
                                     nj, FK, f(AK["cls"]).astype(int), c["w_natK"], es, categorical=cat)
            am = AtomCondModel(name, layout, kind, m25=ms["25"], m45=ms["45"], pca=c["pca"])
        am.calibrator = CumulativeCalibrator().fit(*am.raw(FK), AK["cls"], c["w_natK"])
        joblib.dump(am, mdir / f"atom_{name}.joblib")
        dims[name] = int(F.shape[1])
        log(f"atom model {name} fitted on {len(sel)} rows ({F.shape[1]} features)")
        del F, FK
        gc.collect()
    sd = P(cfg, "esm_features", "train_samples")
    U = _concat_shards(sd, "fit", ["U_X", "U_ra_i", "U_ra_j", "U_y25", "U_pi", "U_sep"])
    UK = _concat_shards(sd, "calib", ["UK_X", "UK_ra_i", "UK_ra_j", "UK_y25", "UK_pi", "UK_sep"])
    u_rows = 0
    if U is not None:
        FU = atomfeat.d792_features(U["U_X"].astype(np.float32), U["U_ra_i"], U["U_ra_j"])
        u_model = fit_binary(FU, U["U_y25"].astype(int), None, cfg["LGBM_ATOM"] | {"n_estimators": 400}, seed, nj)
        u_iso = None
        if UK is not None and UK["UK_y25"].sum() > 5:
            from sklearn.isotonic import IsotonicRegression
            FUK = atomfeat.d792_features(UK["UK_X"].astype(np.float32), UK["UK_ra_i"], UK["UK_ra_j"])
            u_iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
                u_model.predict_proba(FUK)[:, 1], UK["UK_y25"], sample_weight=1.0 / UK["UK_pi"])
        joblib.dump(dict(model=u_model, iso=u_iso, note="unconditional 792-feature binary <=4.55 model trained "
                         "on positives vs UNIFORM atom-pair negatives at 1:5 (expanded-pipeline recipe, LightGBM "
                         "decoder)"), mdir / "atom_U792.joblib")
        u_rows = int(len(FU))
    rep = _report_update(cfg, atom_rows=dict(fit=int(len(AR["cls"])), calib=int(len(AK["cls"])),
                                             fit_class_counts=np.bincount(AR["cls"], minlength=3).tolist()),
                         atom_feature_dims=dims, u792_rows=u_rows)
    _mark_done(cfg, "atom_models")
    return rep


def fit_smoothing_and_prior(cfg, log):
    from . import smoothing as sm
    mdir = P(cfg, "models", "candidates")
    seed, nj, es = cfg["SEED"], cfg["N_JOBS"], cfg["EARLY_STOPPING_ROUNDS"]
    if _stage_done(cfg, "smoothing", [mdir / "smoothing.joblib", mdir / "intra_residue_prior.csv"]):
        log("Smoothing models and intra-residue prior already fitted (reused)")
        return read_json(mdir / "fit_report.json")
    c = _atom_samples(cfg)
    AR, AK = c["AR"], c["AK"]
    F2 = atomfeat.d2_features(AR["ra_i"], AR["ra_j"], c["sep"], c["pcs"][AR["res_row"]])
    F2K = atomfeat.d2_features(AK["ra_i"], AK["ra_j"], c["sepK"], c["pcsK"][AK["res_row"]])
    cat = atomfeat.categorical_indices("D2")
    w_nat, w_natK = c["w_nat"], c["w_natK"]
    wbar = sm.method_a_fit(AR["w"], AR["cls"], w_nat)
    tr = AR["cls"] == 2
    mB = sm.method_b_fit(F2[tr], AR["w"][tr], w_nat[tr], cfg["LGBM_ATOM"] | {"n_estimators": 300}, seed, nj, cat)
    mC = sm.method_c_fit(F2, AR["w"], w_nat, cfg["LGBM_ATOM"], seed, nj, cat, F2K, AK["w"], w_natK, es)
    mD = sm.method_d_fit(F2, AR["d"], AR["cls"], class_weights(AR["cls"].astype(int), w_nat, "sqrt_balanced"),
                         cfg["N_TRANSITION_BINS"], cfg["LGBM_ATOM"], seed, nj, cat, F2K, AK["d"], AK["cls"], w_natK, es,
                         cfg["SWITCH_FUNCTION"])
    joblib.dump(dict(wbar=wbar, B=mB, C=mC, D=mD, layout="D2"), mdir / "smoothing.joblib")
    log(f"Smoothing models fitted; Method A mean transition weight (S2 fit fold) = {wbar:.4f}")
    prior = intra_residue_prior(cfg, pd.read_csv(P(cfg, "datasets", "s2_split.csv")))
    prior.to_csv(mdir / "intra_residue_prior.csv", index=False)
    rep = _report_update(cfg, method_A_mean_transition_weight_S2_train=wbar,
                         method_D_bin_weights=list(map(float, mD.bin_weights)),
                         fitted_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    _mark_done(cfg, "smoothing")
    return rep


def fit_models(cfg, log):
    """All model fitting (used by tests; the notebook calls the four stages separately)."""
    fit_baseline_a(cfg, log)
    fit_residue_improved(cfg, log)
    fit_atom_models(cfg, log)
    return fit_smoothing_and_prior(cfg, log)


def intra_residue_prior(cfg, split):
    """P(class) and mean switching weight for every intra-residue canonical atom pair,
    estimated from S2 FIT structures (depends only on residue type at inference)."""
    acc = {}
    for r in split[split.split == "fit"].itertuples():
        lab = load_npz_checked(label_path(cfg, "S2", r.chain_uid))
        if lab is None:
            continue
        start, count, ra = label_atom_index(lab)
        k, a, b = intra_residue_atom_pairs(start, count)
        if len(k) == 0:
            continue
        n = len(ra)
        keys = lab["intra_i"].astype(np.int64) * n + lab["intra_j"].astype(np.int64)
        o = np.argsort(keys)
        keys, dd = keys[o], lab["intra_d"][o]
        q = a * n + b
        pos = np.clip(np.searchsorted(keys, q), 0, max(len(keys) - 1, 0))
        d = np.full(len(q), np.nan)
        if len(keys):
            hit = keys[pos] == q
            d[hit] = dd[pos[hit]]
        cls = classes_from_distance(d)
        w = np.where(np.isfinite(d), switching_weight(np.nan_to_num(d, nan=99), kind=cfg["SWITCH_FUNCTION"]), 0.0)
        for x, y, c, ww in zip(ra[a], ra[b], cls, w):
            key = (int(x), int(y))
            s = acc.setdefault(key, [0, 0, 0, 0.0])
            s[int(c)] += 1
            s[3] += ww
    rows = []
    for (x, y), (n0, n1, n2, ws) in sorted(acc.items()):
        n = n0 + n1 + n2
        rows.append(dict(ra_i=x, ra_j=y, aa=atomfeat.AA20[int(atomfeat.RESATOM_AA[x])], atom_i=atomfeat.RESATOM_NAME[x],
                         atom_j=atomfeat.RESATOM_NAME[y], n=n, p_inner=n1 / n, p_transition=n2 / n,
                         p_outside=n0 / n, mean_weight=ws / n))
    return pd.DataFrame(rows)


def load_candidates(cfg):
    mdir = P(cfg, "models", "candidates")
    res = {m: joblib.load(mdir / f"res_{m}.joblib") for m in RES_MODELS}
    atom = {m: joblib.load(mdir / f"atom_{m}.joblib") for m in ATOM_MODELS}
    u792 = joblib.load(mdir / "atom_U792.joblib") if (mdir / "atom_U792.joblib").exists() else None
    smooth = joblib.load(mdir / "smoothing.joblib")
    pca = joblib.load(mdir / "pca.joblib")
    rep = read_json(mdir / "fit_report.json")
    prior = pd.read_csv(mdir / "intra_residue_prior.csv")
    return dict(res=res, atom=atom, u792=u792, smooth=smooth, pca=pca, report=rep, prior=prior)


# ============================================================================
# Validation pass (ESM on S2 validation chains) -- stores scores only
# ============================================================================

def _chunked_predict(fn, X, chunk=200_000):
    outs = [fn(X[i:i + chunk]) for i in range(0, len(X), chunk)]
    return tuple(np.concatenate([o[k] for o in outs]) for k in range(len(outs[0])))


def validation_pass(cfg, log, extractor):
    split = pd.read_csv(P(cfg, "datasets", "s2_split.csv"))
    val = split[split.split == "validation"].reset_index(drop=True)
    if cfg["VAL_RES_MAX_CHAINS"]:
        val = val.sample(n=min(len(val), cfg["VAL_RES_MAX_CHAINS"]), random_state=cfg["SEED"]).reset_index(drop=True)
    C = load_candidates(cfg)
    tau = C["report"]["candidate_thresholds_calibration_fold"]
    rng = np.random.default_rng(cfg["SEED"] + 7)
    elig = val[val.reference_length <= (cfg.get("VAL_ATOM_MAX_LEN") or 10 ** 9)]
    atom_ids = set(elig.chain_uid.iloc[: cfg["VAL_ATOM_MAX_CHAINS"]])
    small = val[(val.reference_length <= cfg["UNFILTERED_COMPARATOR_MAX_LEN"]) & (val.reference_length >= 20)]
    comp_ids = set(small.chain_uid.iloc[: cfg["UNFILTERED_COMPARATOR_CHAINS"]])
    odir = P(cfg, "validation_results", "chains")
    odir.mkdir(parents=True, exist_ok=True)
    sig = signature_of({"run": cfg["RUN_SIGNATURE"], "models": C["report"].get("fitted_at")})
    from .io_utils import npz_member
    if any(npz_member(odir / f"{safe_name(u)}.npz", "signature") != sig for u in val.chain_uid):
        from .resume import guard
        guard(cfg, "validation_pass")
    rows = []
    t0 = time.time()
    for k, r in enumerate(val.itertuples()):
        out = odir / f"{safe_name(r.chain_uid)}.npz"
        if npz_member(out, "signature") == sig:          # signature only: no large array reads on resume
            rows.append(dict(chain_uid=r.chain_uid, pdb_id=r.pdb_id, status="reused", file=str(out)))
            continue
        try:
            lab = load_npz_checked(label_path(cfg, "S2", r.chain_uid))
            res = _validate_chain(cfg, extractor, C, tau, lab, r.sequence,
                                  atom_level=r.chain_uid in atom_ids or r.chain_uid in comp_ids,
                                  comparator=r.chain_uid in comp_ids)
            res.update(signature=np.asarray(sig), chain_uid=np.asarray(r.chain_uid), pdb_id=np.asarray(r.pdb_id))
            atomic_savez(out, **res)
            rows.append(dict(chain_uid=r.chain_uid, pdb_id=r.pdb_id, status="ok", file=str(out),
                             atom_level=r.chain_uid in atom_ids, comparator=r.chain_uid in comp_ids))
        except Exception as exc:
            rows.append(dict(chain_uid=r.chain_uid, pdb_id=r.pdb_id, status=f"failed:{type(exc).__name__}:{exc}"))
            log(f"validation FAILED {r.chain_uid}: {exc}")
        if (k + 1) % 25 == 0:
            log(f"validation {k + 1}/{len(val)} ({time.time() - t0:.0f}s)")
        _cuda_empty()
    atomic_to_csv(pd.DataFrame(rows), P(cfg, "validation_results", "validation_pass_manifest.csv"))
    return pd.DataFrame(rows)


def _validate_chain(cfg, extractor, C, tau, lab, sequence, atom_level, comparator):
    L = len(sequence)
    pi, pj, cls, mind, known = all_residue_pairs(lab)
    out = dict(res_cls=cls, res_sep=(pj - pi).astype(np.int16), res_known=known, L=np.int32(L))
    maps = extractor.maps(sequence)
    keepX = {}
    scores = {m: ([], [], [], []) for m in RES_MODELS}
    for a in range(0, len(pi), cfg["PAIR_CHUNK"]):
        b = min(len(pi), a + cfg["PAIR_CHUNK"])
        X = extractor.gather(maps, pi[a:b], pj[a:b])
        anyc = np.zeros(b - a, dtype=bool)
        for m, model in C["res"].items():
            r25, r45 = model.raw(X)
            c25, c45 = model.calibrator.transform(r25, r45)
            for lst, v in zip(scores[m], (c25, c45, r25, r45)):
                lst.append(v.astype(np.float16))
            anyc |= c45 >= tau[m]
        if atom_level:
            sel = np.flatnonzero(anyc | (cls[a:b] >= 1) | comparator)
            keepX[a] = (sel + a, X[sel])
    del maps
    for m in RES_MODELS:
        for name, lst in zip(("c25", "c45", "raw25", "raw45"), scores[m]):
            out[f"res_{m}_{name}"] = np.concatenate(lst)
    if not atom_level:
        return out
    U_idx = np.concatenate([v[0] for v in keepX.values()]) if keepX else np.empty(0, np.int64)
    XU = np.concatenate([v[1] for v in keepX.values()]) if keepX else np.empty((0, 660), np.float32)
    out["U_idx"] = U_idx.astype(np.int64)
    out["U_is_all"] = np.bool_(comparator)
    # canonical atoms from SEQUENCE; join structural labels for observed atoms
    tab = build_chain_atom_table(sequence)
    ra_all = atomfeat.resatom_codes_for_sequence(sequence, tab)
    k_, a_, b_ = enumerate_atom_pairs_for_residue_pairs(pi[U_idx], pj[U_idx], tab["res_atom_start"], tab["res_atom_count"])
    lab_index = {(int(s), str(n)): i for i, (s, n) in enumerate(zip(lab["atom_seq_idx"], lab["atom_name"]))}
    can2lab = np.array([lab_index.get((int(s), str(n)), -1) for s, n in zip(tab["res_idx"], tab["atom_name"])], dtype=np.int64)
    la, lb = can2lab[a_], can2lab[b_]
    obs = (la >= 0) & (lb >= 0)
    d = np.full(len(a_), np.nan, dtype=np.float32)
    if obs.any():
        d[obs] = atom_pair_distance_lookup(lab, la[obs], lb[obs])
    acls = np.where(obs, classes_from_distance(d), -1).astype(np.int8)
    w_true = np.where(obs, np.where(np.isfinite(d), switching_weight(np.nan_to_num(d, nan=99), kind=cfg["SWITCH_FUNCTION"]), 0.0), np.nan)
    sepA = (pj[U_idx][k_] - pi[U_idx][k_]).astype(np.int64)
    pcsU = C["pca"].transform(XU.astype(np.float32)) if len(XU) else np.empty((0, cfg["N_PCA"]))
    out.update(a_U=k_.astype(np.int32), a_atom_i=a_.astype(np.int32), a_atom_j=b_.astype(np.int32),
               a_ra_i=ra_all[a_], a_ra_j=ra_all[b_], a_obs=obs, a_cls=acls, a_d=d.astype(np.float16),
               a_w=w_true.astype(np.float32))
    chunk = atomfeat.atom_chunk_rows(792)
    for m, am in C["atom"].items():
        q25s, q45s, r25s, r45s = [], [], [], []
        for s in range(0, len(k_), chunk):
            e = min(len(k_), s + chunk)
            kk = k_[s:e]
            F = am.features(ra_all[a_[s:e]], ra_all[b_[s:e]], sepA[s:e], esm_rows=XU[kk] if am.layout == "D792" else None,
                            pcs_rows=pcsU[kk] if am.layout == "D2" else None)
            r25, r45 = am.raw(F)
            q25, q45 = am.calibrator.transform(r25, r45)
            q25s.append(q25); q45s.append(q45); r25s.append(r25); r45s.append(r45)
        for name, v in zip(("q25", "q45", "raw25", "raw45"), (q25s, q45s, r25s, r45s)):
            out[f"atom_{m}_{name}"] = (np.concatenate(v) if v else np.empty(0)).astype(np.float16)
    sm = C["smooth"]
    wb, gC, gCr, eD = [], [], [], []
    for s in range(0, len(k_), chunk):
        e = min(len(k_), s + chunk)
        F2 = atomfeat.d2_features(ra_all[a_[s:e]], ra_all[b_[s:e]], sepA[s:e], pcsU[k_[s:e]])
        from .smoothing import method_b_predict
        wb.append(method_b_predict(sm["B"], F2, sm["wbar"]))
        gC.append(sm["C"].predict_conditional(F2, calibrated=True))
        gCr.append(sm["C"].predict_conditional(F2, calibrated=False))
        eD.append(sm["D"].predict_conditional(F2)[0])
    for name, v in (("sm_B_what", wb), ("sm_C_g", gC), ("sm_C_graw", gCr), ("sm_D_e", eD)):
        out[name] = (np.concatenate(v) if v else np.empty(0)).astype(np.float16)
    if comparator and C["u792"] is not None:
        u = C["u792"]
        ps = []
        for s in range(0, len(k_), chunk):
            e = min(len(k_), s + chunk)
            F = atomfeat.d792_features(XU[k_[s:e]], ra_all[a_[s:e]], ra_all[b_[s:e]])
            p = u["model"].predict_proba(F)[:, 1]
            ps.append(u["iso"].predict(p) if u["iso"] is not None else p)
        out["a_U792_p25"] = np.concatenate(ps).astype(np.float16) if ps else np.empty(0, np.float16)
    # accounting: all observed inter-residue atom pairs, and those inside U
    nobs = lab["n_atoms_per_res"].astype(np.int64)
    out["n_obs_atoms_per_res"] = nobs.astype(np.int16)
    out["n_obs_atom_pairs_total"] = np.int64(n_inter_residue_atom_pairs(nobs))
    out["n_obs_atom_pairs_in_U"] = np.int64(obs.sum())
    # per-canonical-atom true sums (over ALL partners, inter-residue)
    nat = len(tab["res_idx"])
    tw = np.zeros(nat)
    lab2can = np.full(len(lab["atom_seq_idx"]), -1, dtype=np.int64)
    lab2can[can2lab[can2lab >= 0]] = np.flatnonzero(can2lab >= 0)
    wl = switching_weight(lab["pair_d"], kind=cfg["SWITCH_FUNCTION"])
    np.add.at(tw, lab2can[lab["pair_i"]], wl)
    np.add.at(tw, lab2can[lab["pair_j"]], wl)
    tw[can2lab < 0] = np.nan
    out["atom_true_wsum"] = tw.astype(np.float32)
    out["atom_res_idx"] = tab["res_idx"]
    out["atom_ra"] = ra_all
    # intra-residue pairs (observed)
    ik, ia, ib = intra_residue_atom_pairs(tab["res_atom_start"], tab["res_atom_count"])
    li, lj = can2lab[ia], can2lab[ib]
    ok = (li >= 0) & (lj >= 0)
    n = len(lab["atom_seq_idx"])
    keys = lab["intra_i"].astype(np.int64) * n + lab["intra_j"].astype(np.int64)
    o = np.argsort(keys)
    keys, dd = keys[o], lab["intra_d"][o]
    lo, hi = np.minimum(li[ok], lj[ok]), np.maximum(li[ok], lj[ok])
    q = lo * n + hi
    pos = np.clip(np.searchsorted(keys, q), 0, max(len(keys) - 1, 0))
    di = np.full(len(q), np.nan)
    if len(keys):
        hit = keys[pos] == q
        di[hit] = dd[pos[hit]]
    out.update(i_ra_i=ra_all[ia[ok]], i_ra_j=ra_all[ib[ok]], i_cls=classes_from_distance(di),
               i_w=np.where(np.isfinite(di), switching_weight(np.nan_to_num(di, nan=99), kind=cfg["SWITCH_FUNCTION"]), 0.0).astype(np.float32),
               i_atom_i=ia[ok].astype(np.int32), i_atom_j=ib[ok].astype(np.int32))
    return out
