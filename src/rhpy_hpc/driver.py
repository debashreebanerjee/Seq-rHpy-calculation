"""One-command HPC driver: runs every stage of the sequence -> contacts -> neighbour lists -> rHpy pipeline,
then the paper experiments, in order, skipping whatever is already finished.

    python -m rhpy_hpc.driver run                 # run / resume everything
    python -m rhpy_hpc.driver run --until s4_predict
    python -m rhpy_hpc.driver run --only compare_rhpy,exp4_groups
    python -m rhpy_hpc.driver run --redo-from compare_rhpy    # reset that stage and everything after it
    python -m rhpy_hpc.driver status
    python -m rhpy_hpc.driver stages
    python -m rhpy_hpc.driver prefetch            # LOGIN NODE: downloads (PDB files, ESM-2 weights, MMseqs2, RCSB)

Exit codes: 0 = pipeline complete, 3 = stopped early (time limit; the next job continues), 2 = a stage failed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import settings as SET
from .state import State, job_id

EXIT_DONE, EXIT_FAILED, EXIT_INCOMPLETE = 0, 2, 3


class Incomplete(Exception):
    """Raised to stop cleanly before the wall-time limit (work so far is checkpointed)."""


class Skip(Exception):
    """Raised by an optional stage that cannot run here (recorded as 'skipped', not an error)."""


# ==========================================================================================================
# context shared by all stages
# ==========================================================================================================

class Ctx:
    def __init__(self, S, need_project=True):
        self.S = S
        self.root = Path(S["project_root"])
        self.results = Path(S["results_root"])
        for d in (self.root / "inputs", self.root / "logs", self.root / "derived", self.results):
            d.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCH_HOME", str(self.root / "checkpoints" / "torch_hub"))
        os.environ.setdefault("RHPY_LOCAL_SCRATCH", str(self.root / "scratch"))
        from rhpy_seq.io_utils import get_logger
        self.logger = get_logger(self.root / "logs",
                                 file_name=f"pipeline_{job_id()}_{time.strftime('%Y%m%d_%H%M%S')}.log")
        self.log = self.logger.info
        self.state = State(self.root)
        self.t_start = time.time()
        dl = os.environ.get("RHPY_DEADLINE")
        self.deadline = float(dl) if dl else None
        self._ex = None
        self._bundle = None
        self.link_user_inputs()
        self.inputs = self.find_inputs()
        self.K = self.open_project() if need_project else None

    # -- time ------------------------------------------------------------------------------------------------
    def minutes_left(self):
        return np.inf if self.deadline is None else (self.deadline - time.time()) / 60

    def check_time(self, what=""):
        if self.minutes_left() < float(self.S["job"]["stop_margin_minutes"]):
            raise Incomplete(f"stopping before the wall-time limit ({self.minutes_left():.0f} min left) {what}")

    # -- inputs ----------------------------------------------------------------------------------------------
    def link_user_inputs(self):
        """Files you put in raghav_rhpy/inputs/ are linked (symlink, or copy if links are not allowed) into
        project/inputs/, where the pipeline looks for them."""
        src = Path(self.S["inputs_root"])
        dst = self.root / "inputs"
        if not src.is_dir() or src.resolve() == dst.resolve():
            return
        for f in sorted(src.iterdir()):
            if not f.is_file() or f.name.startswith("."):
                continue
            t = dst / f.name
            if t.exists() or t.is_symlink():
                if t.is_symlink() and not t.exists():
                    t.unlink()
                else:
                    continue
            try:
                t.symlink_to(f.resolve())
            except OSError:
                shutil.copy2(f, t)

    def _find(self, value, patterns):
        inp = self.root / "inputs"
        if value in (None, "", False):
            return None
        if value != "auto":
            p = Path(os.path.expanduser(str(value)))
            p = p if p.is_absolute() else inp / p
            return p if p.exists() else None
        for pat in patterns:
            c = sorted(x for x in inp.glob(pat) if x.is_file())
            if c:
                return c[0]
        return None

    def find_inputs(self):
        I = self.S["inputs"]
        found = dict(
            s4_fasta=self._find(I["s4_fasta"], ["*s4*dedup*.fasta", "*s4*.fasta", "*S4*.fasta", "*.fasta", "*.fa",
                                                "*.faa"]),
            menv_docx=self._find(I["menv_docx"], ["*MENV*alculation*.docx", "*menv*.docx", "*MENV*.docx"]),
            s2_id_list=self._find(I["s2_id_list"], ["*s2*.txt", "*S2*.txt", "*s2*_ids*.csv", "*S2*_ids*.csv"]),
            rsa_json=self._find(I["rsa_json"], ["rsa_predictions*.json"]),
            actual_rhpy_json=self._find(I["actual_rhpy_json"], ["menv_results*.json"]),
            actual_rhpy_table=self._find(I.get("actual_rhpy_table"), []),
            menv_run_summary=self._find(I["menv_run_summary"], ["*menv_run_summary*.csv"]),
        )
        return found

    # -- project ---------------------------------------------------------------------------------------------
    def overrides(self):
        S = self.S
        ov = dict(S["config_overrides"] or {})
        ov.update(S["rhpy_options"] or {})
        if self.inputs.get("rsa_json"):
            ov["RSA_JSON"] = os.path.relpath(self.inputs["rsa_json"], self.root)
        cp = (S.get("parallel") or {}).get("cpus", "auto")
        if cp not in (None, "auto"):                 # respect a CPU limit in LightGBM fits and MMseqs2 too
            ov["N_JOBS"] = int(cp)
            ov.setdefault("MMSEQS_THREADS", int(cp))
            ov["LABEL_WORKERS"] = min(int(ov.get("LABEL_WORKERS", cp)), int(cp))
        ov["KAGGLE_COLAB_PROJECT_ROOT"] = str(self.root)
        ov["PATHS_NOTE"] = "HPC run"
        return ov

    def open_project(self):
        if self.inputs["s4_fasta"] is None:
            raise FileNotFoundError(f"S4 FASTA not found: put it into {self.root / 'inputs'} "
                                    "(e.g. s4_deduplicated.fasta) or set inputs.s4_fasta in config/run_config.yaml")
        from rhpy_seq import kaggle_stages as KS
        K = KS.open_project(self.root, self.root, self.S["run_mode"], overrides=self.overrides(), sync_mode="none",
                            fasta_name=self.inputs["s4_fasta"].name)
        K.log = self.log
        return K

    @property
    def cfg(self):
        return self.K.cfg

    def check_cutoffs(self):
        """The distance cut-offs must be the same in the configuration and in the code that computes with them."""
        from rhpy_seq import rhpy_compute, switching
        want = (float(self.cfg["R_INNER"]), float(self.cfg["R_OUTER"]))
        have = {"switching.py": (switching.R_INNER, switching.R_OUTER),
                "rhpy_compute.py": (rhpy_compute.R_INNER, rhpy_compute.R_OUTER)}
        bad = {k: v for k, v in have.items() if tuple(map(float, v)) != want}
        if bad:
            raise RuntimeError(f"cut-off mismatch: config R_INNER/R_OUTER = {want} but {bad}. The computation "
                               "uses the constants in src/rhpy_seq/switching.py -- change both together.")
        return want

    # -- lazily loaded heavy objects ------------------------------------------------------------------------
    def extractor(self):
        if self._ex is None:
            import torch
            cfg = self.cfg
            if os.environ.get("RHPY_LOCAL_TEST") == "1":
                sys.path.insert(0, str(Path(self.S["_home"]) / "tests"))
                from test_esm_features import tiny_extractor
                self._ex = tiny_extractor(cfg["ESM_MAX_RESIDUES"], cfg["ESM_WINDOW"], cfg["ESM_STRIDE"])
                self.log("WARNING: RHPY_LOCAL_TEST=1 -> random-weight tiny ESM-2 (plumbing test only)")
            else:
                from rhpy_seq.esm_features import ESMAttentionFeatures
                t0 = time.time()
                self._ex = ESMAttentionFeatures(model_name=cfg["ESM_MODEL"], max_residues=cfg["ESM_MAX_RESIDUES"],
                                                window=cfg["ESM_WINDOW"], stride=cfg["ESM_STRIDE"],
                                                fp16=cfg["ESM_FP16"])
                self.log(f"ESM-2 loaded on {self._ex.device} in {time.time() - t0:.0f}s")
            if self._ex.n_features != 660:
                raise RuntimeError(f"ESM extractor gives {self._ex.n_features} features, expected 660")
            self.log(f"torch {torch.__version__} on {self._ex.device} with {torch.get_num_threads()} thread(s)")
        return self._ex

    def frozen_models_present(self):
        """True when a frozen contact bundle + selection + the S2 split already exist (e.g. copied from the Colab /
        Kaggle Drive folder): the S2 preparation and training stages are then skipped (never retrained)."""
        f = self.root / "models" / "final"
        return ((f / "frozen_bundle.joblib").exists() and (f / "frozen_selection.json").exists()
                and (self.root / "datasets" / "s2_split.csv").exists())

    def skip_if_frozen(self, stage):
        if self.frozen_models_present():
            raise Skip(f"frozen models already present in models/final/ -> '{stage}' not needed (no retraining). "
                       "Delete models/final/ (fresh project) to train again.")

    def bundle(self):
        if self._bundle is None:
            from rhpy_seq import predict
            from rhpy_seq.config import P
            self._bundle = predict.load_bundle(P(self.cfg, "models", "final", "frozen_bundle.joblib"))
        return self._bundle

    # -- data helpers ----------------------------------------------------------------------------------------
    def read_split(self):
        return pd.read_csv(self.root / "datasets" / "s2_split.csv", dtype={"pdb_id": str, "chain_id": str,
                                                                        "chain_uid": str})

    def actual_table(self):
        return self.root / "derived" / "actual_rhpy" / "menv_actual_rhpy.parquet"

    def eval_chains(self, required=True):
        """Chains with actual rHpy values that are in the S4 FASTA (the paper's evaluation set).  Before the
        actual_rhpy stage only the chain IDENTIFIERS of menv_results.json are read (streamed, cached)."""
        p = self.root / "derived" / "eval_chains.json"
        if p.exists():
            return json.loads(p.read_text())["chains"]
        s4 = set(self.K.s4.chain_uid.astype(str))
        js = self.inputs.get("actual_rhpy_json")
        chains = []
        if js is not None:
            from .compare_lowmem import scan_chain_ids
            ids = scan_chain_ids(js, self.root / "derived" / "actual_chain_ids.json", self.log)
            chains = sorted(set(map(str, ids)) & s4)
        elif self.inputs.get("actual_rhpy_table") is not None:
            from rhpy_seq import actual_rhpy as AR
            A = AR.load_actual(self.inputs["actual_rhpy_table"], self.S["inputs"].get("actual_rhpy_columns"),
                               log=self.log)
            chains = sorted(set(A.entry.astype(str)) & s4)
        if required and not chains:
            raise FileNotFoundError("no chains with actual rHpy found: put menv_results.json into project/inputs/ "
                                    "(or set inputs.actual_rhpy_table)")
        return chains

    def eval_pdb_ids(self):
        s4 = self.K.s4.set_index("chain_uid")
        return sorted({str(s4.at[c, "pdb_id"]).upper() for c in self.eval_chains(required=False) if c in s4.index})

    def s4_target(self):
        """S4 records to predict / evaluate, eval chains first."""
        s4 = self.K.s4.copy()
        ev = set(self.eval_chains(required=False))
        if self.S["s4_scope"] == "with_actual_rhpy":
            s4 = s4[s4.chain_uid.isin(ev)]
        elif self.cfg.get("S4_PREDICT_MAX_CHAINS"):
            s4 = s4[s4.chain_uid.isin(ev) | (s4.record_index < self.cfg["S4_PREDICT_MAX_CHAINS"])]
        s4["_prio"] = (~s4.chain_uid.isin(ev)).astype(int)
        return s4.sort_values(["_prio", "record_index"]).drop(columns="_prio")


# ==========================================================================================================
# stages
# ==========================================================================================================

class _LazyExtractor:
    """Passed to the sequential stage functions after the parallel pass: every chain is already done there, so the
    ESM model is only loaded if some chain has to be retried."""

    def __init__(self, c):
        self._c = c

    def __getattr__(self, name):
        return getattr(self._c.extractor(), name)


def _esm_par(c):
    from . import parallel as PAR
    return PAR.plan(c.S, "esm")


def _sorted_by_length(items, length):
    return sorted(items, key=length, reverse=True)


def _sha(p):
    from rhpy_seq.io_utils import sha256_file
    return sha256_file(p)


def st_check_inputs(c: Ctx):
    inv = {}
    for k, p in c.inputs.items():
        inv[k] = None if p is None else dict(path=str(p), bytes=p.stat().st_size, sha256=_sha(p))
    missing = []
    if c.inputs["menv_docx"] is None and c.inputs["s2_id_list"] is None and not (c.root / "datasets" /
                                                                                  "s2_chain_audit.csv").exists():
        missing.append("MENV calculation .docx (Table S2 PDB IDs) or an S2 PDB-ID list (file name containing 's2')")
    if c.inputs["rsa_json"] is None:
        missing.append("rsa_predictions_raw.json (predicted RSA per S4 chain)")
    if c.inputs["actual_rhpy_json"] is None and c.inputs["actual_rhpy_table"] is None:
        missing.append("menv_results.json (actual MENV rHpy)")
    from rhpy_seq.io_utils import atomic_write_json
    atomic_write_json(c.root / "reports" / "input_inventory.json", inv)
    if missing:
        raise FileNotFoundError("missing input file(s) in " + str(c.root / "inputs") + ":\n  - " + "\n  - ".join(missing))
    # an explicitly configured S2 list whose name lacks 's2' is copied so that datasets.recover_s2_ids finds it
    s2l = c.inputs["s2_id_list"]
    if s2l is not None and "s2" not in s2l.name.lower():
        shutil.copy2(s2l, c.root / "inputs" / "s2_ids_from_config.txt")
    ev = c.eval_chains(required=True)
    c.log(f"inputs OK: S4 FASTA {c.inputs['s4_fasta'].name} ({len(c.K.s4)} chains); {len(ev)} S4 chains have "
          f"actual rHpy; RSA {c.inputs['rsa_json'].name}")
    if not (c.root / "datasets" / "s2_split.csv").exists() and c.cfg.get("USE_MMSEQS", True):
        from rhpy_seq import datasets
        exe = datasets.ensure_mmseqs(cache_dir=c.root / "checkpoints" / "bin", log=c.log)
        if exe is None and c.cfg.get("MMSEQS_REQUIRED"):
            raise RuntimeError("MMseqs2 is required (MMSEQS_REQUIRED: true) but could not be run. Install it in the "
                               "conda env (hpc/00_setup_env.sh does) or set MMSEQS_REQUIRED: false.")
        if exe:
            datasets.mmseqs_selftest(exe, log=c.log)
    return dict(n_s4=len(c.K.s4), n_eval_chains=len(ev))


def st_load_s4(c: Ctx):
    from rhpy_seq import pipeline
    s4 = pipeline.load_s4(c.cfg, c.log, c.inputs["s4_fasta"])
    return dict(chains=len(s4), pdb_entries=int(s4.pdb_id.nunique()))


def _rcsb_ok(timeout=10):
    try:
        import requests
        r = requests.head("https://files.rcsb.org/download/1CRN.pdb.gz", timeout=timeout, allow_redirects=True)
        return r.status_code < 500
    except Exception:
        return False


def _require_structures(c: Ctx, ids, what):
    from rhpy_seq import datasets
    sdir = c.root / "pdb_ground_truth" / "structures"
    miss = [i for i in ids if datasets.find_structure_file(i, sdir) is None]
    if miss and not _rcsb_ok():
        raise RuntimeError(f"{len(miss)} {what} structure files are not downloaded yet and RCSB is not reachable "
                           "from this node (compute nodes often have no internet). Run on the LOGIN node:\n"
                           "    bash scripts/prefetch.sh\n(or check the internet connection), then: bash scripts/start.sh")
    return miss


def s2_ids(c: Ctx):
    from rhpy_seq import datasets
    ids, _ = datasets.recover_s2_ids(c.root / "inputs", c.inputs["menv_docx"], log=c.log)
    s4p = set(c.K.s4.pdb_id.dropna())
    ids = [i for i in ids if i not in s4p]
    if c.cfg["S2_MAX_PDBS"]:
        ids = ids[: c.cfg["S2_MAX_PDBS"]]
    return ids


def st_prepare_s2(c: Ctx):
    from rhpy_seq import pipeline
    c.skip_if_frozen("prepare_s2")
    _require_structures(c, s2_ids(c), "S2")
    ok = pipeline.prepare_s2(c.cfg, c.log, c.inputs["menv_docx"], c.K.s4)
    return dict(usable_chains=len(ok))


def st_leakage_and_split(c: Ctx):
    from rhpy_seq import pipeline
    c.skip_if_frozen("leakage_and_split")
    a = pd.read_csv(c.root / "datasets" / "s2_chain_audit.csv", dtype={"pdb_id": str, "chain_id": str,
                                                                     "chain_uid": str})
    ok = a[a.status == "ok"].copy()
    split, audit = pipeline.leakage_and_split(c.cfg, c.log, ok, c.K.s4)
    return dict(split=split.split.value_counts().to_dict(), similarity=audit.get("similarity_method"))


def st_s4_structures(c: Ctx):
    from rhpy_seq import pipeline
    tgt = c.s4_target()
    _require_structures(c, sorted(set(tgt.pdb_id.dropna())), "S4")
    rows = pipeline.s4_structures(dict(c.cfg, S4_EVAL_MAX_CHAINS=None), c.log, tgt)
    return dict(status=rows.status.value_counts().to_dict())


def st_train_pass(c: Ctx):
    from rhpy_seq import pipeline
    from rhpy_seq.config import P
    from rhpy_seq.io_utils import npz_member, safe_name, signature_of
    from . import parallel as PAR
    c.skip_if_frozen("train_pass")
    cfg, split = c.cfg, c.read_split()
    fit = split[split.split == "fit"].reset_index(drop=True)
    cal = split[split.split == "calibration"].reset_index(drop=True)
    shard_dir = P(cfg, "esm_features", "train_samples")
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_fit = max(1, len(fit))
    a_quota = max(1, cfg["A_MAX_TRAIN_SAMPLES"] // n_fit)
    cfg["_MAIN_PER_CHAIN_BUDGET"] = max(50, cfg["MAIN_MAX_TOTAL_ROWS"] // n_fit)       # as in pipeline.train_pass
    u792 = set(fit.chain_uid.iloc[: cfg["U792_MAX_CHAINS"]]) | set(cal.chain_uid.iloc[: max(1, cfg["U792_MAX_CHAINS"] // 4)])
    sig = signature_of({k: cfg[k] for k in ("RUN_SIGNATURE",)} | {"a_quota": a_quota})
    tasks = []
    for role, table in (("fit", fit), ("calib", cal)):
        for k, r in enumerate(table.itertuples()):
            fname = f"{role}_{safe_name(r.chain_uid)}.npz"
            if npz_member(shard_dir / fname, "signature") != sig:
                tasks.append((role, k, r.chain_uid, r.sequence, r.pdb_id, fname))
    if tasks:
        from rhpy_seq.resume import guard
        guard(cfg, "train_pass")
        w, t, h = _esm_par(c)
        tasks = _sorted_by_length(tasks, lambda x: len(x[3]))
        PAR.run_pool(c, "train_pass", PAR.t_train, tasks, w, t, heavy=lambda x: len(x[3]) > PAR.LONG_CHAIN,
                     max_heavy=h, label="S2 chains",
                     extra=dict(shard_dir=str(shard_dir), sig=sig, a_quota=a_quota, u792=u792))
    # sequential pass: every chain is 'reused' now; writes train_pass_status.csv exactly as before
    pipeline.train_pass(cfg, c.log, _LazyExtractor(c), split)


def _fit(fn_name):
    def run(c: Ctx):
        from rhpy_seq import pipeline
        c.skip_if_frozen(fn_name)
        getattr(pipeline, fn_name)(c.cfg, c.log)
    run.__name__ = f"st_{fn_name}"
    return run


def st_validation_pass(c: Ctx):
    from rhpy_seq import pipeline
    from rhpy_seq.config import P
    from rhpy_seq.io_utils import npz_member, safe_name, signature_of
    from . import parallel as PAR
    c.skip_if_frozen("validation_pass")
    cfg = c.cfg
    split = pd.read_csv(P(cfg, "datasets", "s2_split.csv"))                 # identical to pipeline.validation_pass
    val = split[split.split == "validation"].reset_index(drop=True)
    if cfg["VAL_RES_MAX_CHAINS"]:
        val = val.sample(n=min(len(val), cfg["VAL_RES_MAX_CHAINS"]), random_state=cfg["SEED"]).reset_index(drop=True)
    C_ = pipeline.load_candidates(cfg)
    tau = C_["report"]["candidate_thresholds_calibration_fold"]
    elig = val[val.reference_length <= (cfg.get("VAL_ATOM_MAX_LEN") or 10 ** 9)]
    atom_ids = set(elig.chain_uid.iloc[: cfg["VAL_ATOM_MAX_CHAINS"]])
    small = val[(val.reference_length <= cfg["UNFILTERED_COMPARATOR_MAX_LEN"]) & (val.reference_length >= 20)]
    comp_ids = set(small.chain_uid.iloc[: cfg["UNFILTERED_COMPARATOR_CHAINS"]])
    odir = P(cfg, "validation_results", "chains")
    odir.mkdir(parents=True, exist_ok=True)
    sig = signature_of({"run": cfg["RUN_SIGNATURE"], "models": C_["report"].get("fitted_at")})
    del C_
    tasks = [(r.chain_uid, r.sequence, r.pdb_id, f"{safe_name(r.chain_uid)}.npz") for r in val.itertuples()
             if npz_member(odir / f"{safe_name(r.chain_uid)}.npz", "signature") != sig]
    if tasks:
        from rhpy_seq.resume import guard
        guard(cfg, "validation_pass")
        w, t, h = _esm_par(c)
        PAR.run_pool(c, "validation_pass", PAR.t_val, _sorted_by_length(tasks, lambda x: len(x[1])), w, t,
                     heavy=lambda x: len(x[1]) > PAR.LONG_CHAIN, max_heavy=h, label="S2 validation chains",
                     extra=dict(odir=str(odir), sig=sig, tau=tau, atom_ids=atom_ids, comp_ids=comp_ids))
    man = pipeline.validation_pass(cfg, c.log, _LazyExtractor(c))
    return dict(status=man.status.str.split(":").str[0].value_counts().to_dict())


def st_select_and_freeze(c: Ctx):
    from rhpy_seq import selection
    if c.frozen_models_present():
        sel = json.loads((c.root / "models" / "final" / "frozen_selection.json").read_text())
        c.log("frozen models present: selection reused, not re-frozen")
        return {k: sel.get(k) for k in ("residue_model", "atom_model", "smoothing_method", "thresholds")}
    sel = selection.select_and_freeze(c.cfg, c.log)
    return {k: sel.get(k) for k in ("residue_model", "atom_model", "smoothing_method", "thresholds")}


def st_freeze_prob_smoothing(c: Ctx):
    from rhpy_seq import kaggle_stages as KS
    out = KS.stage_freeze_probabilistic_smoothing(c.K)
    return dict(selected_method=out.get("selected_method"))


def st_s2_figures(c: Ctx):
    from rhpy_seq import plots, selection
    from rhpy_seq.config import P
    F, V = P(c.cfg, "figures"), P(c.cfg, "validation_results")
    F.mkdir(parents=True, exist_ok=True)
    if not (V / "validation_pass_manifest.csv").exists():
        raise Skip("no S2 validation files (models were copied in frozen)")
    made, errs = [], []

    def tryit(name, fn):
        try:
            fn()
            made.append(name)
        except Exception as exc:          # figures never stop the pipeline
            errs.append(f"{name}: {type(exc).__name__}: {exc}")
    tryit("switching_function", lambda: plots.plot_switching(F / "switching_function.png"))
    man = pd.read_csv(V / "validation_pass_manifest.csv")
    files = [f for f in man.query("status in ['ok','reused']").file if Path(f).exists()]
    vch = [selection._load_chain(f) for f in files[:400]]
    tryit("pr_residue_le_4p55", lambda: plots.plot_pr_from_chains(vch, ["A", "B", "C"], "res_{}_c25", lambda x: x == 1,
                                                                  "S2 validation: residue pairs, d <= 4.55 A",
                                                                  F / "pr_residue_le_4p55.png"))
    tryit("pr_residue_le_4p75", lambda: plots.plot_pr_from_chains(vch, ["A", "B", "C"], "res_{}_c45", lambda x: x >= 1,
                                                                  "S2 validation: residue pairs, d <= 4.75 A",
                                                                  F / "pr_residue_le_4p75.png"))
    del vch

    def atom_bars():
        a = pd.read_csv(V / "atom_system_comparison.csv").query("probabilities == 'cal' and task == 'atom_inner_le_4p55'")
        plots.plot_metric_bars(a, "atom_model", ["average_precision", "f1", "mcc"],
                               "S2 validation: atom pairs d <= 4.55 A (natural prevalence)", F / "atom_models_inner.png")
    tryit("atom_models_inner", atom_bars)
    tryit("expected_weight_calibration", lambda: plots.plot_weight_calibration(
        pd.read_csv(V / "smoothing_expected_weight_calibration.csv"), F / "expected_weight_calibration.png"))
    for e in errs:
        c.log(f"figure skipped -- {e}")
    return dict(made=made, skipped=errs)


def st_cleanup_s2(c: Ctx):
    if not (c.S["cleanup"]["enabled"] and c.S["cleanup"]["s2_intermediates_after_freeze"]):
        raise Skip("cleanup disabled in config")
    from .cleanup import cleanup_s2
    keep = c.eval_pdb_ids() if c.S["cleanup"]["keep_eval_chain_files"] else []
    return cleanup_s2(c.cfg, c.log, keep_pdb_ids=keep)


def st_s4_predict(c: Ctx):
    from rhpy_seq import kaggle_stages as KS
    from rhpy_seq import predict, resume
    from rhpy_seq.config import P
    from .cleanup import is_cleaned
    if is_cleaned(c.root, "s4"):
        raise RuntimeError("S4 per-chain prediction files were already cleaned up; re-predicting would redo the whole "
                           "S4 set. Delete project/state/CLEANED_s4.json only if that is what you want.")
    cfg, log = c.cfg, c.log
    B = c.bundle()
    sig, accepted = predict.prediction_signatures(cfg, B["sha256"])
    tgt = c.s4_target()
    comp = resume.completed_s4_chains(cfg, tgt, B["sha256"], accepted)
    done = set(comp[comp.status.isin(KS.KAGGLE_KINDS)].chain_uid) if len(comp) else set()
    todo = tgt[~tgt.chain_uid.isin(done)]
    log(f"S4 prediction: {len(tgt)} target chains, {len(done)} already predicted, {len(todo)} to do "
        f"(chains with actual rHpy first)")
    s4i = c.K.s4.set_index("chain_uid")
    rows = []
    if len(todo):
        from . import parallel as PAR
        w, t, h = _esm_par(c)
        tasks = _sorted_by_length([(u, s4i.loc[u]) for u in todo.chain_uid], lambda x: int(x[1].length))
        rows = PAR.run_pool(c, "s4_predict", PAR.t_s4, tasks, w, t, heavy=lambda x: int(x[1].length) > PAR.LONG_CHAIN,
                            max_heavy=h, label="S4 chains",
                            extra=dict(sig=sig, bundle_path=str(P(cfg, "models", "final", "frozen_bundle.joblib"))))
        pd.DataFrame(rows).to_csv(P(cfg, "s4_test_results", f"hpc_prediction_log_{job_id()}.csv"), index=False)
    fails = [r for r in rows if not str(r.get("status", "")).startswith("ok")]
    return dict(target=len(tgt), already=len(done), new=len(rows), failed=len(fails))


def st_s4_manifest(c: Ctx):
    from rhpy_seq.config import P
    from rhpy_seq.io_utils import atomic_to_csv, safe_name
    tgt = c.s4_target().sort_values("record_index")
    pdir, cdir = P(c.cfg, "s4_test_results", "predictions"), P(c.cfg, "s4_neighbourlists", "chains")
    rows = []
    for r in tgt.itertuples():
        st = safe_name(r.chain_uid)
        base = dict(record_index=r.record_index, header=getattr(r, "header", r.chain_uid), chain_uid=r.chain_uid,
                    pdb_id=r.pdb_id, chain_id=r.chain_id, length=r.length)
        mp = pdir / f"{st}.meta.json"
        if mp.exists():
            meta = json.loads(mp.read_text())
            meta.update(residue_file=str(pdir / f"{st}.npz"), atom_pair_file=str(cdir / f"{st}.parquet"))
            rows.append(dict(base, **{k: v for k, v in meta.items() if k not in base}))
        else:
            rows.append(dict(base, status="not_predicted"))
    man = pd.DataFrame(rows)
    atomic_to_csv(man, P(c.cfg, "s4_test_results", "prediction_manifest.csv"))
    return dict(status=man.status.astype(str).value_counts().to_dict())


def st_s4_evaluate(c: Ctx):
    from rhpy_seq import evaluate
    rep, summ = evaluate.s4_evaluate(c.cfg, c.log, c.K.s4, c.bundle())
    return dict(n_chains_evaluated=summ.get("n_chains_evaluated"))


def st_s4_figures(c: Ctx):
    from rhpy_seq import plots
    from rhpy_seq.config import P
    rep = pd.read_csv(P(c.cfg, "s4_test_results", "s4_metrics_by_stratum.csv"))
    s4a = rep[rep.stratum == "all"].rename(columns={"average_precision_hist": "average_precision"})
    plots.plot_metric_bars(s4a, "task", ["average_precision", "f1", "mcc"], "S4 external test (frozen thresholds)",
                           P(c.cfg, "figures", "s4_test_metrics.png"))


def _part_pool(c, kind, parts, extra=None):
    from . import parallel as PAR
    parts = sorted(set(int(p) for p in parts))
    if len(parts) > 1:
        w, t, _ = PAR.plan(c.S, "cpu")
        PAR.run_pool(c, kind, PAR.t_stage_part, [(kind, k) for k in parts], w, t, extra=extra, label="parts",
                     with_s4=True)


def st_neighbour_lists(c: Ctx):
    from rhpy_seq import kaggle_stages as KS
    inv = KS.prediction_inventory(c.K)
    comp = inv[inv.complete]
    _part_pool(c, "neighbour_lists", (comp.record_index // int(c.cfg["SHARD_CHAINS"])).unique())
    idx = KS.stage_neighbour_lists(c.K)            # sequential pass: unchanged shards are skipped; writes summary
    return dict(parts=int(idx.part.nunique()) if len(idx) else 0)


def st_legacy_export(c: Ctx):
    if not c.S["stages"]["legacy_export"]:
        raise Skip("stages.legacy_export is false")
    from rhpy_seq import export
    idx, cov, comb = export.export_all(c.cfg, c.log, c.K.s4, c.bundle())
    return dict(parts=len(idx))


def st_nonredundant(c: Ctx):
    from rhpy_seq import kaggle_stages as KS
    pidx = c.K.read_csv(f"{KS.PS}/INDEX_probabilistic_smoothing.csv")
    if pidx is not None:
        _part_pool(c, "nonredundant", pidx[pidx.file == "D"].part.unique())
    KS.stage_nonredundant(c.K)


def st_rhpy(c: Ctx):
    from rhpy_seq import kaggle_stages as KS
    ridx = KS._rhpy_index(c.K)
    _part_pool(c, "rhpy", ridx[ridx.file == "F"].part.unique(), extra=dict(rsa_rel=c.cfg.get("RSA_JSON")))
    KS.stage_rhpy(c.K, rsa_rel=c.cfg.get("RSA_JSON"))


def st_actual_rhpy(c: Ctx):
    from . import compare_lowmem as CL
    out = c.actual_table()
    if c.inputs.get("actual_rhpy_json") is not None:
        CL.flatten_menv_json(c.inputs["actual_rhpy_json"], out, c.log)
    else:
        from rhpy_seq import actual_rhpy as AR
        from rhpy_seq.io_utils import atomic_to_parquet
        A = AR.load_actual(c.inputs["actual_rhpy_table"], c.S["inputs"].get("actual_rhpy_columns"), log=c.log)
        A = A.rename(columns={"entry": "chain_uid"})
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_to_parquet(A, out)
    matched, info = CL.validate_against_s4(out, c.K.s4, c.log)
    from rhpy_seq.io_utils import atomic_write_json
    atomic_write_json(c.root / "derived" / "eval_chains.json",
                      dict(chains=matched, info=info, first_read_of_actual_values=time.strftime("%Y-%m-%d %H:%M:%S"),
                           note="actual rHpy values are read for the first time here, after every model, threshold "
                                "and smoothing method was frozen on S2"))
    return dict(matched_chains=len(matched), matched_rows=info["matched_rows"])


def st_oracle(c: Ctx):
    if not c.S["stages"]["oracle"]:
        raise Skip("stages.oracle is false")
    from rhpy_seq import kaggle_stages as KS
    from . import compare_lowmem as CL
    ev = c.eval_chains()
    _part_pool(c, "oracle", [k for k, _, _ in CL.g_parts(c.K, ev)],
               extra=dict(rsa_rel=c.cfg.get("RSA_JSON"), chains=ev))
    rsa, _ = KS.load_rsa(c.K, c.cfg.get("RSA_JSON"))
    info = CL.oracle_for_chains(c.K, ev, rsa, c.log)
    if not info["chains"]:
        raise Skip("no S4 structure labels for the evaluation chains")
    return info


def st_compare_rhpy(c: Ctx):
    from . import compare_lowmem as CL
    res, m = CL.stage_compare_lowmem(c.K, c.actual_table(), c.eval_chains(),
                                     column_map=c.S["inputs"].get("actual_rhpy_columns"),
                                     n_boot=int(c.S["experiments"]["n_boot"]), log=c.log)
    h = res["summary"].get("headline", {})
    return dict(n_groups=int(len(m)), n_chains=int(m.chain_uid.nunique()),
                pearson_r=h.get("pearson_r"), MAE=h.get("MAE"))


def st_rcsb_metadata(c: Ctx):
    if not c.S["stages"]["rcsb_metadata"]:
        raise Skip("stages.rcsb_metadata is false")
    from . import rcsb_meta
    split_ids = sorted(set(c.read_split().pdb_id.astype(str))) if (c.root / "datasets" / "s2_split.csv").exists() else []
    out = rcsb_meta.fetch(c.root / "derived" / "rcsb_metadata.json", c.eval_pdb_ids(), split_ids, c.log)
    if out is None:
        raise Skip("RCSB data API not reachable from this node (no internet? run bash scripts/prefetch.sh when online)")
    return dict(entries=len(out.get("entries", {})))


def st_exp2_leakage(c: Ctx):
    from .paper import leakage
    return leakage.run(c)


def st_esm_embeddings(c: Ctx):
    if not c.S["stages"]["esm_embedding_baseline"]:
        raise Skip("stages.esm_embedding_baseline is false")
    from .paper import esm_embed
    return esm_embed.run(c)


def st_exp1_baselines(c: Ctx):
    from .paper import baselines
    return baselines.run(c)


def st_exp3_ablation(c: Ctx):
    from .paper import ablation
    return ablation.run(c)


def st_exp4_groups(c: Ctx):
    from .paper import groups
    return groups.run(c)


def st_exp5_robustness(c: Ctx):
    from .paper import robustness
    return robustness.run(c)


def st_sanity_tests(c: Ctx):
    if not c.S["stages"]["sanity_and_unit_tests"]:
        raise Skip("stages.sanity_and_unit_tests is false")
    from rhpy_seq import sanity
    from rhpy_seq.config import P
    from .cleanup import is_cleaned
    s4 = c.K.s4
    if is_cleaned(c.root, "s4"):
        # the per-chain S4 files these checks read were removed by cleanup_final; the checks ran before that
        p = P(c.cfg, "reports", "sanity_checks.csv")
        chk = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["check", "status", "detail"])
        c.log("sanity checks: S4 per-chain files already cleaned up -> keeping the earlier report "
              "(project/reports/sanity_checks.csv); running the unit tests only")
    else:
        seq = s4[s4.chain_uid.isin(c.eval_chains())].sequence.iloc[0]
        chk = sanity.run_all(c.cfg, s4, c.extractor(), c.bundle(), sample_sequence=seq[:300])
    home = Path(c.S["_home"])
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(home / "tests")], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(home / "src")})
    (P(c.cfg, "reports") / "unit_tests_output.txt").write_text(r.stdout + r.stderr)
    counts = chk.status.value_counts().to_dict() if "status" in chk else {}
    c.log(f"sanity checks: {counts}; unit tests exit code {r.returncode}")
    if r.returncode != 0:
        c.log("WARNING: unit tests failed -- see project/reports/unit_tests_output.txt")
    return dict(sanity=counts, unit_tests_exit=r.returncode, unit_tests_tail=r.stdout[-300:])


def st_collect_results(c: Ctx):
    from . import results
    return results.collect(c)


def st_exp6_repro(c: Ctx):
    from .paper import repro
    return repro.run(c)


def st_cleanup_final(c: Ctx):
    cl = c.S["cleanup"]
    if not (cl["enabled"] and cl["s4_intermediates_at_end"]):
        raise Skip("cleanup disabled in config")
    from .cleanup import cleanup_s4, disk_usage_table
    keep = c.eval_chains() if cl["keep_eval_chain_files"] else []
    keep_pdb = c.eval_pdb_ids() if cl["keep_eval_chain_files"] else []
    out = cleanup_s4(c.cfg, c.log, keep_chain_uids=keep, keep_pdb_ids=keep_pdb,
                     legacy_parts=bool(cl.get("delete_legacy_export_parts")))
    du = disk_usage_table(c.root)
    du.to_csv(c.root / "reports" / "disk_usage_after_cleanup.csv", index=False)
    (c.results / "logs_and_runtime").mkdir(parents=True, exist_ok=True)
    du.to_csv(c.results / "logs_and_runtime" / "disk_usage_after_cleanup.csv", index=False)
    shutil.copy2(c.root / "reports" / "cleanup_log.csv", c.results / "logs_and_runtime" / "cleanup_log.csv") \
        if (c.root / "reports" / "cleanup_log.csv").exists() else None
    return out


def st_finalize(c: Ctx):
    """refresh RESULTS/00_SUMMARY after the reproducibility package and the clean-up"""
    from . import results
    from .cleanup import disk_usage_table
    du = disk_usage_table(c.root)
    du.to_csv(c.root / "reports" / "disk_usage_final.csv", index=False)
    (c.results / "logs_and_runtime").mkdir(parents=True, exist_ok=True)
    du.to_csv(c.results / "logs_and_runtime" / "disk_usage_final.csv", index=False)
    results.collect(c)
    return dict(project_gb=round(float(du.gb.sum()), 2))


# name, function, kind  (net = needs internet unless prefetched; esm = ESM-2 on parallel CPU workers;
#                        fit = long model fit using all CPUs)
STAGES = [
    ("check_inputs", st_check_inputs, "cpu"),
    ("load_s4", st_load_s4, "cpu"),
    ("prepare_s2", st_prepare_s2, "net"),
    ("leakage_and_split", st_leakage_and_split, "cpu"),
    ("s4_structures", st_s4_structures, "net"),
    ("train_pass", st_train_pass, "esm"),
    ("fit_baseline_a", _fit("fit_baseline_a"), "fit"),
    ("fit_residue_improved", _fit("fit_residue_improved"), "fit"),
    ("fit_atom_models", _fit("fit_atom_models"), "fit"),
    ("fit_smoothing_and_prior", _fit("fit_smoothing_and_prior"), "fit"),
    ("validation_pass", st_validation_pass, "esm"),
    ("select_and_freeze", st_select_and_freeze, "fit"),
    ("freeze_prob_smoothing", st_freeze_prob_smoothing, "fit"),
    ("s2_figures", st_s2_figures, "cpu"),
    ("cleanup_s2", st_cleanup_s2, "cpu"),
    ("s4_predict", st_s4_predict, "esm"),
    ("s4_manifest", st_s4_manifest, "cpu"),
    ("s4_evaluate", st_s4_evaluate, "cpu"),
    ("s4_figures", st_s4_figures, "cpu"),
    ("neighbour_lists", st_neighbour_lists, "cpu"),
    ("legacy_export", st_legacy_export, "cpu"),
    ("nonredundant", st_nonredundant, "cpu"),
    ("rhpy", st_rhpy, "cpu"),
    ("actual_rhpy", st_actual_rhpy, "cpu"),
    ("oracle", st_oracle, "cpu"),
    ("compare_rhpy", st_compare_rhpy, "cpu"),
    ("rcsb_metadata", st_rcsb_metadata, "net"),
    ("exp2_leakage", st_exp2_leakage, "cpu"),
    ("esm_embeddings", st_esm_embeddings, "esm"),
    ("exp1_baselines", st_exp1_baselines, "cpu"),
    ("exp3_ablation", st_exp3_ablation, "cpu"),
    ("exp4_groups", st_exp4_groups, "cpu"),
    ("exp5_robustness", st_exp5_robustness, "cpu"),
    ("sanity_tests", st_sanity_tests, "esm"),
    ("collect_results", st_collect_results, "cpu"),
    ("exp6_repro", st_exp6_repro, "cpu"),
    ("cleanup_final", st_cleanup_final, "cpu"),
    ("finalize", st_finalize, "cpu"),
]
ORDER = [s[0] for s in STAGES]
DESCRIPTION = {
    "check_inputs": "find + checksum input files, MMseqs2 self-test",
    "load_s4": "S4 FASTA -> datasets/s4_chains.csv",
    "prepare_s2": "S2 IDs -> PDB structures -> chains -> contact labels",
    "leakage_and_split": "remove S4 overlap from S2; MMseqs2 30% clusters; grouped fit/calibration/validation split",
    "s4_structures": "S4 structures -> evaluation labels (never used by inference)",
    "train_pass": "ESM-2 attention features of S2 training samples (parallel CPU workers)",
    "fit_baseline_a": "LightGBM baseline A (original notebook)",
    "fit_residue_improved": "residue models B / C",
    "fit_atom_models": "atom-pair models",
    "fit_smoothing_and_prior": "expected-weight smoothing + intra-residue prior",
    "validation_pass": "score every candidate on S2 validation (parallel CPU workers)",
    "select_and_freeze": "choose models + thresholds on S2 validation; freeze bundle",
    "freeze_prob_smoothing": "strip (4.55-4.75 A) weight smoothing, chosen on S2",
    "s2_figures": "S2 validation figures",
    "cleanup_s2": "delete S2 intermediate .npz / structures",
    "s4_predict": "sequence-only prediction of S4 (parallel CPU workers)",
    "s4_manifest": "prediction manifest",
    "s4_evaluate": "S4 contact metrics (AP, F1, MCC, ...) with CIs",
    "s4_figures": "S4 metric figure",
    "neighbour_lists": "Files A-E: inner / strip / weighted neighbour lists",
    "legacy_export": "optional Part-I export (off by default)",
    "nonredundant": "File F: non-redundant contact list per functional group",
    "rhpy": "File G: Hpy_A, BF, tHpy, rHpy per functional group",
    "actual_rhpy": "flatten menv_results.json, match to S4 (first read of actual values)",
    "oracle": "true-contact rHpy of evaluation chains (diagnostic)",
    "compare_rhpy": "K11 predicted vs actual rHpy (low memory)",
    "rcsb_metadata": "RCSB resolution / method / class / Pfam / UniProt",
    "exp2_leakage": "Experiment 2: leakage audit + identity-controlled evaluation",
    "esm_embeddings": "ESM-2 embeddings of evaluation chains (parallel CPU, for Exp. 1)",
    "exp1_baselines": "Experiment 1: baselines",
    "exp3_ablation": "Experiment 3: ablation",
    "exp4_groups": "Experiment 4: functional-group-level evaluation",
    "exp5_robustness": "Experiment 5: robustness / generalisation",
    "sanity_tests": "sanity checks + unit tests",
    "collect_results": "fill RESULTS/",
    "exp6_repro": "Experiment 6: reproducibility package",
    "cleanup_final": "delete S4 per-chain intermediates",
    "finalize": "refresh RESULTS/00_SUMMARY.md, disk usage",
}
OPTIONAL = {"legacy_export", "oracle", "rcsb_metadata", "esm_embeddings", "sanity_tests", "cleanup_s2",
            "cleanup_final", "s2_figures", "s4_figures"}


# ==========================================================================================================
# runner
# ==========================================================================================================

def run(args):
    S = SET.load(args.config)
    c = Ctx(S)
    st = c.state
    if args.redo_from:
        st.reset_from(ORDER, args.redo_from)
        st.clear_failed()
    if args.clear_failed:
        st.clear_failed()
    if st.failed.exists():
        c.log("a previous stage FAILED (project/state/FAILED):\n" + st.failed.read_text()[:3000])
        c.log("fix the cause, then start again with:  bash scripts/start.sh   (it clears the marker)")
        return EXIT_FAILED
    st.acquire_lock()
    r_in, r_out = c.check_cutoffs()
    from . import parallel as PAR
    we, te, he = PAR.plan(S, "esm")
    wc, tc, _ = PAR.plan(S, "cpu")
    c.log(f"cut-offs: inner <= {r_in} A, strip {r_in}-{r_out} A | CPU parallelism: ESM {we} worker(s) x {te} "
          f"thread(s) (<= {he} long chains at once), per-part stages {wc} worker(s); RAM available "
          f"{PAR.mem_available_gb():.0f} GB")
    c.log(f"=== rHpy driver | job {job_id()} | project {c.root} | mode {S['run_mode']} | scope {S['s4_scope']} | "
          f"run signature {c.cfg['RUN_SIGNATURE']} ({c.cfg.get('RESUME_STATE')}) | "
          f"time left {c.minutes_left():.0f} min ===")
    only = set(args.only.split(",")) if args.only else None
    if only and (only - set(ORDER)):
        raise KeyError(f"unknown stage(s) {sorted(only - set(ORDER))}")
    runtime = []
    try:
        for name, fn, kind in STAGES:
            if only is not None and name not in only:
                continue
            if only is None and st.is_done(name):
                continue
            if kind == "fit" and c.minutes_left() < float(S["job"]["min_minutes_for_fit_stage"]):
                raise Incomplete(f"only {c.minutes_left():.0f} min left: not starting '{name}' (non-resumable fit); "
                                 "the next job starts it")
            c.check_time(f"before '{name}'")
            c.log(f"----- stage {name} [{kind}] -----")
            st.start(name)
            t0 = time.time()
            try:
                info = fn(c)
                st.done(name, time.time() - t0, info)
                c.log(f"stage {name} done in {(time.time() - t0) / 60:.1f} min")
            except Skip as why:
                st.done(name, time.time() - t0, dict(reason=str(why)), status="skipped")
                c.log(f"stage {name} SKIPPED: {why}")
            runtime.append(dict(stage=name, seconds=round(time.time() - t0, 1), job=job_id()))
            _append_runtime(c, runtime[-1])
            if args.until and name == args.until:
                c.log(f"--until {args.until} reached")
                return EXIT_INCOMPLETE
        if only is None:
            todo = [s for s in ORDER if not st.is_done(s)]
            if todo:
                c.log(f"not finished: {todo}")
                return EXIT_INCOMPLETE
            st.complete.write_text(time.ctime() + "\n")
            c.log(f"=== PIPELINE COMPLETE. Results: {c.results} ===")
        return EXIT_DONE
    except Incomplete as why:
        cur = next((s for s in ORDER if st.get(s).get("status") == "running"), None)
        if cur:
            st.interrupted(cur, str(why))
        c.log(f"STOPPED EARLY: {why}")
        return EXIT_INCOMPLETE
    except Exception:
        tb = traceback.format_exc()
        cur = next((s for s in ORDER if st.get(s).get("status") == "running"), "unknown")
        st.fail(cur, tb)
        c.log(f"STAGE FAILED: {cur}\n{tb}")
        return EXIT_FAILED
    finally:
        st.release_lock()


def _append_runtime(c, row):
    p = c.root / "reports" / "hpc_runtime.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(row, peak_rss_gb=_rss())]).to_csv(p, mode="a", header=not p.exists(), index=False)


def _rss():
    from rhpy_seq.io_utils import peak_rss_gb
    return round(peak_rss_gb(), 2)


def status(args):
    S = SET.load(args.config)
    st = State(S["project_root"])
    print(f"project: {S['project_root']}")
    rows = []
    for name, _, kind in STAGES:
        d = st.get(name)
        rows.append(dict(stage=name, kind=kind, status=d.get("status", "-"),
                         finished=d.get("finished_at", d.get("at", "")),
                         minutes=round(d["seconds"] / 60, 1) if "seconds" in d else ""))
    with pd.option_context("display.max_rows", 200, "display.width", 160):
        print(pd.DataFrame(rows).to_string(index=False))
    if st.failed.exists():
        print("\nFAILED marker present:\n" + st.failed.read_text()[:2000])
    if st.complete.exists():
        print("\nPIPELINE COMPLETE:", st.complete.read_text().strip())
    if st.lock.exists():
        print("\nlock:", st.lock.read_text().strip())
    return 0


def prefetch(args):
    """Everything that needs the internet, for HPCs whose compute nodes are offline. Run on the login node."""
    S = SET.load(args.config)
    c = Ctx(S)
    from rhpy_seq import datasets
    c.log("prefetch 1/4: MMseqs2")
    exe = datasets.ensure_mmseqs(cache_dir=c.root / "checkpoints" / "bin", log=c.log)
    c.log(f"  mmseqs: {exe}")
    if not args.skip_esm:
        c.log(f"prefetch 2/4: ESM-2 weights ({c.cfg['ESM_MODEL']}) into TORCH_HOME={os.environ['TORCH_HOME']}")
        import esm
        model, _ = esm.pretrained.load_model_and_alphabet(c.cfg["ESM_MODEL"])
        del model
    c.log("prefetch 3/4: PDB structures (S2 training set + S4 targets); cached files are skipped")
    need_s2 = (c.inputs["menv_docx"] or c.inputs["s2_id_list"]) and not c.frozen_models_present()
    ids = s2_ids(c) if need_s2 else []
    if not need_s2:
        c.log("  (frozen models present or no S2 list: S2 structures are not needed)")
    ids += sorted(set(c.s4_target().pdb_id.dropna()))
    ids = sorted(set(ids))
    res = datasets.download_many(ids, c.root / "pdb_ground_truth" / "structures", c.cfg["S2_DOWNLOAD_WORKERS"], c.log)
    bad = {k: v[1] for k, v in res.items() if v[0] is None}
    c.log(f"  structures: {len(ids) - len(bad)} available, {len(bad)} failed (failed entries are recorded as "
          f"'structure_unavailable' later; that is normal for obsolete IDs)")
    if S["stages"]["rcsb_metadata"]:
        c.log("prefetch 4/4: RCSB metadata (resolution, method, keywords, Pfam, UniProt)")
        from . import rcsb_meta
        split_ids = (sorted(set(c.read_split().pdb_id.astype(str))) if (c.root / "datasets" / "s2_split.csv").exists()
                     else s2_ids(c) if (c.inputs["menv_docx"] or c.inputs["s2_id_list"]) else [])
        rcsb_meta.fetch(c.root / "derived" / "rcsb_metadata.json", c.eval_pdb_ids(), split_ids, c.log)
    c.log("prefetch finished -- you can now start the run (bash scripts/start.sh)")
    return 0


def list_stages(args):
    for i, (name, fn, kind) in enumerate(STAGES):
        print(f"{i:2d}  {name:24s} {kind:4s} {'opt' if name in OPTIONAL else '   '}  {DESCRIPTION.get(name, '')}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rhpy_hpc.driver")
    ap.add_argument("--config", default=None, help="config/run_config.yaml by default")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--only", default=None, help="comma-separated stage names (runs them even if done)")
    r.add_argument("--until", default=None, help="stop after this stage")
    r.add_argument("--redo-from", default=None, help="reset this stage and every later stage, then run")
    r.add_argument("--clear-failed", action="store_true", help="remove the FAILED marker before running")
    sub.add_parser("status")
    sub.add_parser("stages")
    p = sub.add_parser("prefetch")
    p.add_argument("--skip-esm", action="store_true")
    args = ap.parse_args(argv)
    fn = dict(run=run, status=status, stages=list_stages, prefetch=prefetch)[args.cmd]
    return fn(args)


if __name__ == "__main__":
    sys.exit(main())
