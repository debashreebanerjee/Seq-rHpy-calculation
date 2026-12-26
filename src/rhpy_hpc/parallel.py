"""CPU parallelism for a single multi-core Linux machine (no GPU, no scheduler).

ESM-2 650M runs on the CPU.  One PyTorch process cannot use 16-20 cores efficiently on one protein at a time, so
the per-chain work is spread over W worker processes with T threads each (W x T ~= the CPUs you give the run):

  train_pass       ESM-2 training samples of the S2 fit / calibration chains
  validation_pass  ESM-2 scores of every candidate model on the S2 validation chains
  s4_predict       sequence-only prediction of every S4 chain
  esm_embeddings   ESM-2 embeddings for the Experiment-1 baseline (one task = one shard of 500 chains)
  neighbour_lists  Files A-E, one task = one shard          (index CSVs are updated under a file lock)
  nonredundant     File F, one task = one part
  rhpy             File G, one task = one part
  oracle           true-contact rHpy, one task = one part

Results are IDENTICAL to running the chains one after another: every chain keeps its own random seed (taken from
its position in the full list) and writes its own file; afterwards the ordinary sequential stage function runs
once, finds every chain done ("reused") and writes the manifests exactly as before.

Memory: each ESM worker holds the model (~2.6 GB) plus the attention maps of the chain it is working on (a few
hundred MB for typical chains, up to ~8 GB for a 1,022-residue window).  Long chains are therefore scheduled so
that at most `max_long_jobs` of them run at the same time.  If a worker is killed (out of memory), the pool is
restarted with one worker fewer and only the unfinished chains are retried.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

LONG_CHAIN = 600            # residues: a chain this long counts as a "long" (memory-heavy) ESM job
_G = {}                     # per-worker globals


# ==========================================================================================================
# sizing
# ==========================================================================================================

def mem_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return 16.0


def plan(S, kind="esm"):
    """(workers, threads per worker, max simultaneous long ESM jobs) from config + this machine."""
    P = S.get("parallel", {}) or {}
    cpus = P.get("cpus") or "auto"
    n_os = os.cpu_count() or 4
    cpus = n_os if cpus == "auto" else max(1, min(int(cpus), n_os))
    ram = P.get("ram_gb") or "auto"
    ram = mem_available_gb() if ram == "auto" else float(ram)
    if kind == "esm":
        t = max(1, int(P.get("threads_per_esm_worker", 4)))
        w = P.get("esm_workers", "auto")
        if w == "auto":
            w = max(1, min(cpus // t, int((ram - 4) // 5)))
        w = max(1, int(w))
        heavy = P.get("max_long_jobs", "auto")
        if heavy == "auto":
            heavy = max(1, min(w, int((ram - 4 - 4 * w) // 6) + 1))
        return w, max(1, cpus // w), max(1, int(heavy))
    w = P.get("cpu_workers", "auto")
    if w == "auto":
        w = max(1, min(cpus, int((ram - 2) // 3)))
    w = max(1, int(w))
    return w, max(1, cpus // w), w


# ==========================================================================================================
# worker side
# ==========================================================================================================

def _init(spec):
    th = str(spec["threads"])
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = th
    home = spec["home"]
    for p in (os.path.join(home, "src"), os.path.join(home, "tests")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import torch
        torch.set_num_threads(int(th))
        torch.set_num_interop_threads(1)
    except Exception:                          # noqa: BLE001
        pass
    _G.clear()
    _G.update(spec)
    logdir = Path(spec["cfg"]["PATHS"]["logs"])
    logdir.mkdir(parents=True, exist_ok=True)
    _G["logfile"] = logdir / f"worker_{spec['kind']}_{os.getpid()}.log"


def _log(msg):
    with open(_G["logfile"], "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + f" | {msg}\n")


def _extractor():
    if "ex" not in _G:
        cfg = _G["cfg"]
        if _G.get("local_test"):
            from test_esm_features import tiny_extractor
            _G["ex"] = tiny_extractor(cfg["ESM_MAX_RESIDUES"], cfg["ESM_WINDOW"], cfg["ESM_STRIDE"])
        else:
            from rhpy_seq.esm_features import ESMAttentionFeatures
            _G["ex"] = ESMAttentionFeatures(model_name=cfg["ESM_MODEL"], max_residues=cfg["ESM_MAX_RESIDUES"],
                                            window=cfg["ESM_WINDOW"], stride=cfg["ESM_STRIDE"], fp16=False)
    return _G["ex"]


def _project():
    if "K" not in _G:
        from rhpy_seq import kaggle_stages as KS
        from rhpy_seq.kaggle_drive import connect
        root = _G["cfg"]["PROJECT_ROOT"]
        K = KS.Project(_G["cfg"], connect(root, root, "none", log=_log), _log, _G["s4"])
        _G["K"] = K
    return _G["K"]


def t_train(item):
    """One S2 training chain (same body as pipeline.train_pass)."""
    import numpy as np
    from rhpy_seq.io_utils import atomic_savez, load_npz_checked, npz_member
    from rhpy_seq.pipeline import label_path
    from rhpy_seq.sampling import build_chain_samples
    cfg, a = _G["cfg"], _G["extra"]
    role, k, uid, seq, pdb, fname = item
    out = Path(a["shard_dir"]) / fname
    if npz_member(out, "signature") == a["sig"]:
        return dict(chain_uid=uid, status="reused")
    t0 = time.time()
    try:
        lab = load_npz_checked(label_path(cfg, "S2", uid))
        if lab is None or str(lab["sequence"]) != seq:
            raise RuntimeError("label file missing or sequence mismatch")
        rng = np.random.default_rng(np.random.SeedSequence([cfg["SEED"], 1 if role == "fit" else 2, k]))
        ex = _extractor()
        maps = ex.maps(seq)
        # per-chain quota a_quota = A_MAX // n_fit, so the running remainder of the sequential loop never binds
        samp = build_chain_samples(lab, maps, ex, cfg, role, rng, a["a_quota"], cfg["A_MAX_TRAIN_SAMPLES"],
                                   do_792u=uid in a["u792"])
        del maps
        samp.update(signature=np.asarray(a["sig"]), chain_uid=np.asarray(uid), pdb_id=np.asarray(pdb))
        atomic_savez(out, compressed=False, **samp)
        return dict(chain_uid=uid, status="ok", seconds=round(time.time() - t0, 1))
    except Exception as exc:                   # noqa: BLE001
        _log(f"train FAILED {uid}: {exc}")
        return dict(chain_uid=uid, status=f"failed:{type(exc).__name__}:{exc}")


def t_val(item):
    """One S2 validation chain (same body as pipeline.validation_pass)."""
    import numpy as np
    from rhpy_seq import pipeline
    from rhpy_seq.io_utils import atomic_savez, load_npz_checked, npz_member
    cfg, a = _G["cfg"], _G["extra"]
    uid, seq, pdb, fname = item
    out = Path(a["odir"]) / fname
    if npz_member(out, "signature") == a["sig"]:
        return dict(chain_uid=uid, status="reused")
    t0 = time.time()
    try:
        if "C" not in _G:
            _G["C"] = pipeline.load_candidates(cfg)
        lab = load_npz_checked(pipeline.label_path(cfg, "S2", uid))
        res = pipeline._validate_chain(cfg, _extractor(), _G["C"], a["tau"], lab, seq,
                                       atom_level=uid in a["atom_ids"] or uid in a["comp_ids"],
                                       comparator=uid in a["comp_ids"])
        res.update(signature=np.asarray(a["sig"]), chain_uid=np.asarray(uid), pdb_id=np.asarray(pdb))
        atomic_savez(out, **res)
        return dict(chain_uid=uid, status="ok", seconds=round(time.time() - t0, 1))
    except Exception as exc:                   # noqa: BLE001
        _log(f"validation FAILED {uid}: {exc}")
        return dict(chain_uid=uid, status=f"failed:{type(exc).__name__}:{exc}")


def t_s4(item):
    """One S4 chain: sequence-only prediction (kaggle_stages._predict_one)."""
    from rhpy_seq import kaggle_stages as KS
    from rhpy_seq import predict
    cfg, a = _G["cfg"], _G["extra"]
    uid, rec = item
    if "B" not in _G:
        _G["B"] = predict.load_bundle(a["bundle_path"])
    t0 = time.time()
    out = KS._predict_one(cfg, _log, _extractor(), _G["B"], a["sig"], uid, rec)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def t_embed(item):
    """One shard of ESM-2 embeddings (PCA-reduced)."""
    import joblib
    import numpy as np
    from .paper.esm_embed import _embed
    cfg, a = _G["cfg"], _G["extra"]
    k, chains = item
    out = Path(a["dir"]) / f"shard_{k:04d}.npz"
    if out.exists():
        return dict(shard=k, status="reused")
    if "pca" not in _G:
        _G["pca"] = joblib.load(a["pca"])
    ex = _extractor()
    layer = int(ex.model.num_layers)
    bc = ex.alphabet.get_batch_converter()
    arrs = {f"e_{i}": _G["pca"].transform(_embed(ex.model, bc, ex.device, a["seqs"][u], layer, cfg["ESM_WINDOW"],
                                                 cfg["ESM_STRIDE"])).astype(np.float16)
            for i, u in enumerate(chains)}
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, chains=np.asarray(chains), **arrs)
    tmp.replace(out)
    return dict(shard=k, status="ok", chains=len(chains))


def t_stage_part(item):
    """One shard / part of the per-part stages (neighbour lists, File F, File G, oracle)."""
    from rhpy_seq import kaggle_stages as KS
    kind, k = item
    K = _project()
    t0 = time.time()
    if kind == "neighbour_lists":
        KS.stage_neighbour_lists(K, shards=[k])
    elif kind == "nonredundant":
        KS.stage_nonredundant(K, parts=[k])
    elif kind == "rhpy":
        KS.stage_rhpy(K, parts=[k], rsa_rel=_G["extra"]["rsa_rel"])
    elif kind == "oracle":
        from . import compare_lowmem as CL
        if "rsa" not in _G:
            _G["rsa"], _ = KS.load_rsa(K, _G["extra"]["rsa_rel"])
        CL.oracle_for_chains(K, _G["extra"]["chains"], _G["rsa"], _log, parts=[k])
    return dict(part=k, status="ok", seconds=round(time.time() - t0, 1))


# ==========================================================================================================
# main side
# ==========================================================================================================

def run_pool(c, kind, fn, tasks, workers, threads, extra=None, heavy=None, max_heavy=None, label="tasks",
             with_s4=False):
    """Run fn over tasks in `workers` spawned processes.  heavy(task) -> bool marks memory-heavy tasks; at most
    max_heavy of them run concurrently.  Returns the list of results.  Retries with fewer workers if a worker
    dies (e.g. killed by the out-of-memory killer)."""
    import multiprocessing as mp
    tasks = list(tasks)
    if not tasks:
        return []
    spec = dict(kind=kind, cfg=c.cfg, home=c.S["_home"], threads=threads, extra=extra or {},
                local_test=os.environ.get("RHPY_LOCAL_TEST") == "1", s4=c.K.s4 if with_s4 else None)
    results, todo = [], list(range(len(tasks)))
    heavy = heavy or (lambda t: False)
    max_heavy = max_heavy or workers
    t0 = time.time()
    while todo:
        w = max(1, min(workers, len(todo)))
        c.log(f"[parallel] {kind}: {len(todo)} {label} on {w} worker process(es) x {threads} thread(s)"
              + (f", at most {max_heavy} long chain(s) at a time" if max_heavy < w else ""))
        pending_light = [i for i in todo if not heavy(tasks[i])]
        pending_heavy = [i for i in todo if heavy(tasks[i])]
        running = {}
        n_heavy = 0
        done_idx = set()
        broken = False
        last = time.time()
        try:
            with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn"), initializer=_init,
                                     initargs=(spec,)) as ex:
                while pending_light or pending_heavy or running:
                    while len(running) < w and (pending_light or pending_heavy):
                        if pending_heavy and n_heavy < max_heavy:
                            i = pending_heavy.pop(0)
                            n_heavy += 1
                        elif pending_light:
                            i = pending_light.pop(0)
                        else:
                            break
                        running[ex.submit(fn, tasks[i])] = i
                    if not running:
                        break
                    fin, _ = wait(list(running), return_when=FIRST_COMPLETED)
                    for f in fin:
                        i = running.pop(f)
                        if heavy(tasks[i]):
                            n_heavy -= 1
                        results.append(f.result())
                        done_idx.add(i)
                    if time.time() - last > 120 or not (pending_light or pending_heavy or running):
                        n = len(done_idx)
                        el = time.time() - t0
                        rest = len(todo) - n
                        c.log(f"[parallel] {kind}: {n}/{len(todo)} done | {el / 60:.1f} min | "
                              f"ETA {rest * el / max(n, 1) / 3600:.1f} h")
                        last = time.time()
                    c.check_time(f"({kind}; the next run continues where this one stopped)")
        except BrokenProcessPool:
            broken = True
        todo = [i for i in todo if i not in done_idx]
        if broken:
            if workers <= 1 and max_heavy <= 1:
                raise RuntimeError(f"{kind}: a worker process died even with a single worker (out of memory?). "
                                   "Free RAM / lower parallel.threads_per_esm_worker, then start again.")
            workers = max(1, w - 1)
            max_heavy = max(1, min(max_heavy, workers) - (1 if max_heavy > 1 else 0))
            c.log(f"[parallel] {kind}: a worker process died (probably out of memory) -> retrying the "
                  f"{len(todo)} unfinished {label} with {workers} worker(s), {max_heavy} long chain(s) at a time")
            time.sleep(5)
    return results
