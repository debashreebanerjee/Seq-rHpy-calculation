"""Small I/O utilities: atomic writes, hashing, signatures, logging, resources."""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import resource
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "seqonly-rhpy1-v1.0"
FEATURE_SCHEMA_660 = "esm2_t33_650M_sym_apc_layer-major_head-minor_triu_k1_v1"


def safe_name(identifier: str) -> str:
    """Filesystem-safe, collision-resistant file stem for a chain identifier."""
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", str(identifier))
    return f"{stem}_{hashlib.sha1(str(identifier).encode()).hexdigest()[:8]}"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def stable_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def signature_of(obj) -> str:
    return hashlib.sha256(stable_json(obj).encode()).hexdigest()[:20]


def atomic_write_bytes(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path, text: str):
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def atomic_savez(path, compressed=True, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    os.replace(tmp, path)


def load_npz_checked(path, expected: dict | None = None):
    """Load an npz fully into memory; return None if missing/corrupt/mismatched."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    except Exception:
        return None
    if expected:
        for k, v in expected.items():
            if k not in data or str(data[k]) != str(v):
                return None
    return data


def npz_member(path, key):
    """Read ONE small member of an .npz (e.g. its signature) without loading the large arrays.
    Returns the member as str, or None if the file/member is missing or unreadable."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            return str(z[key]) if key in z.files else None
    except Exception:
        return None


def atomic_to_parquet(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def atomic_to_csv(df, path, gzip_output=False):
    """Fast CSV writer (pyarrow C++ writer; pandas fallback)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv
        table = pa.Table.from_pandas(df, preserve_index=False)
        if gzip_output:
            with pa.CompressedOutputStream(str(tmp), "gzip") as out:
                pacsv.write_csv(table, out)
        else:
            pacsv.write_csv(table, str(tmp))
    except Exception:
        if gzip_output:
            with gzip.open(tmp, "wt", newline="", compresslevel=3) as f:
                df.to_csv(f, index=False)
        else:
            df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def get_logger(log_dir=None, name="rhpy_seq", file_name="pipeline.log"):
    logger = logging.getLogger(name)
    if getattr(logger, "_configured", False):
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / file_name)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    logger._configured = True
    return logger


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


@contextmanager
def stage_timer(name, records: list | None = None, log=None):
    """Record wall-clock time, peak RSS and (if available) peak GPU memory."""
    gpu0 = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            gpu0 = True
    except Exception:
        pass
    t0 = time.time()
    rec = {"stage": name, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        yield rec
    finally:
        rec["seconds"] = round(time.time() - t0, 2)
        rec["peak_rss_gb_process"] = round(peak_rss_gb(), 3)
        if gpu0:
            import torch
            rec["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
        if records is not None:
            records.append(rec)
        if log is not None:
            (log.info if hasattr(log, "info") else log)(f"[{name}] {rec['seconds']} s | peak RSS {rec['peak_rss_gb_process']} GB"
                     + (f" | peak GPU {rec.get('peak_gpu_gb')} GB" if gpu0 else ""))


def backup_if_different(path, new_text: str) -> str:
    """Never silently overwrite a different source file: back it up first."""
    path = Path(path)
    if path.exists():
        old = path.read_text()
        if old == new_text:
            return "unchanged"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bak = path.with_name(path.name + f".bak-{stamp}")
        shutil.copy2(path, bak)
        atomic_write_text(path, new_text)
        return f"updated (previous version backed up to {bak.name})"
    atomic_write_text(path, new_text)
    return "created"


def dir_size_gb(path) -> float:
    total = 0
    for p in Path(path).rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / 1024 ** 3
