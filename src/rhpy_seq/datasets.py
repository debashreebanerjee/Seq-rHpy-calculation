"""Dataset preparation: S2 identifier recovery, S4 FASTA loading, RCSB downloads,
structure-derived chain tables + labels, deduplication, similarity audit, split."""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .chemistry import is_canonical_sequence
from .io_utils import atomic_savez, atomic_write_json, read_json, safe_name

PDB_ID_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")


# ----------------------------------------------------------------------------
# S2 identifiers
# ----------------------------------------------------------------------------

def docx_text(path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf8", errors="ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", "", xml)


def extract_table_ids(text: str, start_label="Table S2", end_label="Table S4"):
    a = text.find(start_label)
    if a < 0:
        return []
    b = text.find(end_label, a + len(start_label))
    seg = text[a: b if b > 0 else len(text)]
    ids = re.findall(r"['‘’\"]([0-9][A-Za-z0-9]{3})['‘’\"]", seg)
    seen, out = set(), []
    for i in ids:
        u = i.upper()
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def recover_s2_ids(input_dir, menv_docx=None, log=print):
    """Search supplied inputs for a real S2 table first (CSV/FASTA/TXT whose name
    contains 's2'), otherwise extract 'Table S2' from the MENV calculation docx."""
    input_dir = Path(input_dir)
    report = {"searched": [], "source": None}
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file():
            continue
        n = p.name.lower()
        report["searched"].append(p.name)
        if "s2" in n and p.suffix.lower() in (".csv", ".tsv", ".txt", ".fasta", ".fa"):
            log(f"Found candidate S2 file: {p.name} (inspect it; using docx table unless it has PDB IDs)")
            try:
                txt = p.read_text(errors="ignore")
                ids = sorted({m.upper() for m in re.findall(r"\b([0-9][A-Za-z0-9]{3})(?:_[A-Za-z0-9]+)?\b", txt)})
                if len(ids) > 50:
                    report["source"] = f"file:{p.name}"
                    return ids, report
            except Exception:
                pass
    if menv_docx is None:
        cands = [p for p in input_dir.rglob("*.docx") if "menv" in p.name.lower()]
        menv_docx = cands[0] if cands else None
    if menv_docx is None:
        raise FileNotFoundError("No S2 table found and no MENV calculation .docx in inputs/")
    ids = extract_table_ids(docx_text(menv_docx))
    report["source"] = f"docx:{Path(menv_docx).name}:Table S2"
    report["n_ids"] = len(ids)
    return ids, report


def table_s4_ids_from_docx(menv_docx):
    txt = docx_text(menv_docx)
    a = txt.find("Table S4")
    return extract_table_ids(txt[a:], "Table S4", "\u0000") if a >= 0 else []


# ----------------------------------------------------------------------------
# S4 FASTA
# ----------------------------------------------------------------------------

def parse_fasta(path):
    recs, header, seq = [], None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    recs.append((header, "".join(seq)))
                header, seq = line[1:].strip(), []
            else:
                seq.append(line.replace(" ", ""))
    if header is not None:
        recs.append((header, "".join(seq)))
    return recs


def parse_chain_header(header: str):
    token = header.split()[0]
    m = re.match(r"^([0-9][A-Za-z0-9]{3})[_|:\.]?(.*)$", token)
    if not m:
        return None, None
    return m.group(1).upper(), (m.group(2) or "").strip("_|: ")


def load_s4_fasta(path):
    rows = []
    for k, (h, s) in enumerate(parse_fasta(path)):
        pdb, ch = parse_chain_header(h)
        seq = s.upper()
        rows.append(dict(record_index=k, header=h, pdb_id=pdb, chain_id=ch,
                         chain_uid=f"{pdb}_{ch}" if pdb else f"REC{k:06d}", sequence=seq, length=len(seq),
                         canonical=is_canonical_sequence(seq),
                         noncanonical_letters="".join(sorted(set(seq) - set("ACDEFGHIKLMNPQRSTVWY")))))
    df = pd.DataFrame(rows)
    df["duplicate_header"] = df.duplicated("header", keep=False)
    return df


# ----------------------------------------------------------------------------
# RCSB downloads
# ----------------------------------------------------------------------------

def _valid_structure_bytes(raw: bytes, fmt: str) -> bool:
    try:
        txt = gzip.decompress(raw)[:2_000_000]
    except Exception:
        return False
    return (b"ATOM  " in txt or b"HETATM" in txt) if fmt == "pdb" else (b"_atom_site" in txt)


def download_structure(pdb_id, out_dir, session=None, retries=3, timeout=90):
    """Download PDB format (gz) and fall back to mmCIF (gz).  Returns (path, status)."""
    import requests
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt, ext in (("pdb", ".pdb.gz"), ("cif", ".cif.gz")):
        p = out_dir / f"{pdb_id.upper()}{ext}"
        if p.exists() and p.stat().st_size > 200:
            return p, f"cached_{fmt}"
    sess = session or requests.Session()
    last = "unknown_error"
    for fmt, ext in (("pdb", ".pdb.gz"), ("cif", ".cif.gz")):
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}{ext[:-3]}.gz"
        for attempt in range(retries):
            try:
                r = sess.get(url, timeout=timeout)
                if r.status_code == 404:
                    last = f"404_{fmt}"
                    break
                r.raise_for_status()
                if not _valid_structure_bytes(r.content, fmt):
                    last = f"invalid_{fmt}"
                    break
                p = out_dir / f"{pdb_id.upper()}{ext}"
                tmp = p.with_name(p.name + ".part")
                tmp.write_bytes(r.content)
                os.replace(tmp, p)
                return p, f"downloaded_{fmt}"
            except Exception as exc:
                last = f"error_{fmt}:{type(exc).__name__}"
                time.sleep(2 * (attempt + 1))
    return None, last


def download_many(pdb_ids, out_dir, workers=8, log=print):
    import requests
    sess = requests.Session()
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_structure, i, out_dir, sess): i for i in pdb_ids}
        for n, f in enumerate(as_completed(futs), 1):
            i = futs[f]
            try:
                results[i] = f.result()
            except Exception as exc:
                results[i] = (None, f"error:{type(exc).__name__}")
            if n % 200 == 0 or n == len(futs):
                log(f"downloads {n}/{len(futs)}")
    return results


def find_structure_file(pdb_id, struct_dir):
    for ext in (".pdb.gz", ".cif.gz", ".pdb", ".cif"):
        p = Path(struct_dir) / f"{pdb_id.upper()}{ext}"
        if p.exists():
            return p
    return None


# ----------------------------------------------------------------------------
# Structure -> chains -> labels  (STRUCTURE SIDE ONLY)
# ----------------------------------------------------------------------------

def process_pdb_entry(pdb_id, struct_path, dataset, label_dir, wanted=None, min_len=2, signature=""):
    """Parse one entry, build per-chain label files.

    dataset 'S2': every protein chain with observed length >= min_len; reference
                  sequence = observed residues (structure-derived, as in the original).
    dataset 'S4': only chains in `wanted` {chain_id: fasta_sequence}; the FASTA
                  sequence is the reference and is aligned to the observed residues.
    Returns list of per-chain audit rows (every wanted chain gets a row).
    """
    from .labels import (align_reference_to_observed, chain_label_arrays, extract_protein_chains,
                         interchain_contact_counts, parse_structure, read_seqres)
    rows = []
    try:
        st = parse_structure(struct_path, pdb_id)
        recs = extract_protein_chains(st, pdb_id)
        seqres = read_seqres(struct_path)
    except Exception as exc:
        if wanted:
            return [dict(dataset=dataset, pdb_id=pdb_id, chain_id=c, chain_uid=f"{pdb_id}_{c}",
                         status=f"parse_error:{type(exc).__name__}") for c in wanted]
        return [dict(dataset=dataset, pdb_id=pdb_id, chain_id="", chain_uid="", status=f"parse_error:{type(exc).__name__}")]
    by_chain = {r["chain_id"]: r for r in recs}
    inter = interchain_contact_counts(recs)
    targets = wanted if wanted is not None else {r["chain_id"]: None for r in recs}
    for ch, ref in targets.items():
        uid = f"{pdb_id}_{ch}"
        row = dict(dataset=dataset, pdb_id=pdb_id, chain_id=ch, chain_uid=uid, n_chains_in_entry=len(recs), **inter)
        rec = by_chain.get(ch)
        if rec is None:
            row["status"] = "chain_not_found_in_structure"
            rows.append(row)
            continue
        obs = rec["observed_sequence"]
        reference = obs if ref is None else ref
        row.update(observed_length=len(obs), reference_length=len(reference),
                   seqres_length=len(seqres.get(ch, "")),
                   n_modified_mapped=rec["n_modified_mapped"], n_nonstandard=rec["n_nonstandard"],
                   nonstandard_names=rec["nonstandard_names"], n_nucleotide=rec["n_nucleotide"],
                   n_altloc_atoms=rec["n_altloc_atoms"], n_oxt_ignored=rec["n_oxt"],
                   n_hetero_standard=rec["n_hetero_standard"])
        if ref is None and len(obs) < min_len:
            row["status"] = "too_short"
            rows.append(row)
            continue
        mapping, mstat = align_reference_to_observed(reference, obs)
        row["mapping_status"] = mstat
        if mapping is None:
            row["status"] = mstat
            if rec["n_nucleotide"] > 0 and rec["n_nucleotide"] >= len(obs):
                row["status"] = "suspected_non_protein_polymer"
            rows.append(row)
            continue
        lab = chain_label_arrays(rec, reference, mapping)
        n_obs_res = int(lab["observed_res"].sum())
        row.update(mapped_residues=n_obs_res, coverage=n_obs_res / max(1, len(reference)),
                   observed_atoms=int(len(lab["atom_seq_idx"])),
                   atom_pairs_inner=int((lab["pair_d"] <= 4.55).sum()),
                   atom_pairs_transition=int((lab["pair_d"] > 4.55).sum()),
                   residue_pairs_le_4p75=int(len(lab["res_keys"])),
                   residue_pairs_inner=int((lab["res_min_d"] <= 4.55).sum()))
        lab["chain_uid"] = np.asarray(uid)
        lab["dataset"] = np.asarray(dataset)
        lab["signature"] = np.asarray(signature)
        path = Path(label_dir) / f"{safe_name(uid)}.npz"
        atomic_savez(path, **lab)
        row["label_file"] = str(path)
        row["sequence"] = reference
        row["status"] = "ok"
        rows.append(row)
    return rows


def _label_work(job):
    pdb_id, wanted, dataset, struct_dir, label_dir, status_dir, signature, min_len = job
    path = find_structure_file(pdb_id, struct_dir)
    if path is None:
        if wanted:
            rows = [dict(dataset=dataset, pdb_id=pdb_id, chain_id=c, chain_uid=f"{pdb_id}_{c}",
                         status="structure_unavailable") for c in wanted]
        else:
            rows = [dict(dataset=dataset, pdb_id=pdb_id, chain_id="", chain_uid="", status="structure_unavailable")]
    else:
        try:
            rows = process_pdb_entry(pdb_id, path, dataset, label_dir, wanted, min_len, signature)
        except Exception as exc:  # never lose a chain silently
            rows = [dict(dataset=dataset, pdb_id=pdb_id, chain_id=c, chain_uid=f"{pdb_id}_{c}",
                         status=f"label_error:{type(exc).__name__}:{exc}") for c in (wanted or [""])]
    atomic_write_json(Path(status_dir) / f"{pdb_id}.json", {"signature": signature, "rows": rows})
    return rows


def build_labels(dataset, entries, struct_dir, label_dir, status_dir, signature, min_len=2, log=print,
                 workers=1):
    """entries: dict pdb_id -> wanted ({chain: seq} for S4, None for S2). Checkpointed per entry."""
    status_dir = Path(status_dir)
    status_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    todo = []
    for pdb_id, wanted in entries.items():
        sp = status_dir / f"{pdb_id}.json"
        prev = read_json(sp)
        if prev and prev.get("signature") == signature:
            all_rows.extend(prev["rows"])
        else:
            todo.append((pdb_id, wanted))
    log(f"{dataset}: {len(entries) - len(todo)} entries reused, {len(todo)} to process")
    jobs = [(pdb_id, wanted, dataset, str(struct_dir), str(label_dir), str(status_dir), signature, min_len)
            for pdb_id, wanted in todo]
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for n, rows in enumerate(ex.map(_label_work, jobs, chunksize=4), 1):
                all_rows.extend(rows)
                if n % 200 == 0 or n == len(jobs):
                    log(f"{dataset} labels {n}/{len(jobs)} ({time.time() - t0:.0f}s)")
    else:
        for n, job in enumerate(jobs, 1):
            all_rows.extend(_label_work(job))
            if n % 100 == 0 or n == len(jobs):
                log(f"{dataset} labels {n}/{len(jobs)} ({time.time() - t0:.0f}s)")
    return pd.DataFrame(all_rows)


# ----------------------------------------------------------------------------
# Similarity: MMseqs2 (preferred) or an approximate k-mer fallback
# ----------------------------------------------------------------------------

# Why the earlier version failed on Colab:
#   * the binary was extracted onto Google Drive (a FUSE mount: files there are not
#     executable -> "Permission denied", and a broken copy was then re-used on every run);
#   * MMseqs2's tmp directory was on Drive too, and MMseqs2 creates symlinks there,
#     which the Drive mount does not support;
#   * stderr was never shown, so the failure reason was invisible.
# Now: the binary and every MMseqs2 working file live on the VM's LOCAL disk; only the
# final TSV results (and a copy of the downloaded tarball, as a cache) go to Drive.

MMSEQS_SOURCES = (
    "https://github.com/soedinglab/MMseqs2/releases/latest/download/mmseqs-linux-{v}.tar.gz",
    "https://mmseqs.com/latest/mmseqs-linux-{v}.tar.gz",
)
MMSEQS_INFO = {}          # filled by ensure_mmseqs: exe, version, source, attempts


def local_scratch(sub=""):
    """A LOCAL (non-Drive) scratch directory: /content/rhpy_local on Colab, else $TMPDIR."""
    import tempfile
    root = os.environ.get("RHPY_LOCAL_SCRATCH") or (
        "/content/rhpy_local" if Path("/content").is_dir() else os.path.join(tempfile.gettempdir(), "rhpy_local"))
    p = Path(root) / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def cpu_variants():
    """MMseqs2 builds this CPU can run, fastest first."""
    import platform
    if platform.machine().lower() in ("aarch64", "arm64"):
        return ["arm64"]
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        flags = ""
    out = []
    if re.search(r"\bavx2\b", flags):
        out.append("avx2")
    if re.search(r"\bsse4_1\b", flags):
        out.append("sse41")
    return out + ["sse2"]


def mmseqs_version(exe, timeout=60):
    """Version string if the binary actually executes here, else None."""
    try:
        r = subprocess.run([str(exe), "version"], capture_output=True, text=True, timeout=timeout)
        if r.returncode == 0 and (r.stdout.strip() or r.stderr.strip()):
            return (r.stdout.strip() or r.stderr.strip()).splitlines()[0]
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)
        txt = (r.stdout or "") + (r.stderr or "")
        if "MMseqs2" in txt or "mmseqs" in txt.lower():
            m = re.search(r"Version:\s*(\S+)", txt)
            return m.group(1) if m else "unknown"
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _chmod_x(path):
    try:
        os.chmod(path, os.stat(path).st_mode | 0o111)
    except OSError:
        pass


def _download(url, dest, timeout=300):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "rhpy-seq"})
    part = Path(str(dest) + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    if part.stat().st_size < 1_000_000:
        raise RuntimeError(f"download too small ({part.stat().st_size} bytes)")
    os.replace(part, dest)


def _extract_tar(tar_path, dest):
    import tarfile
    dest = Path(dest).resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not str((dest / m.name).resolve()).startswith(str(dest)):
                raise RuntimeError(f"unsafe path in archive: {m.name}")
        try:
            tf.extractall(dest, filter="data")
        except TypeError:                      # Python < 3.12
            tf.extractall(dest)


def ensure_mmseqs(cache_dir=None, log=print, allow_conda=True, allow_apt=True):
    """Find a WORKING mmseqs binary or install one on local disk.  Returns its path or None.

    Order: $MMSEQS_EXE, PATH, earlier local install, tarball cached on Drive,
    GitHub release, mmseqs.com, conda (bioconda), apt (Ubuntu package 'mmseqs2').
    Every candidate is verified by executing it; failures are collected in
    MMSEQS_INFO['attempts'] and printed only if everything fails."""
    MMSEQS_INFO.clear()
    attempts = []
    variants = cpu_variants()
    inst = local_scratch("bin")

    def ok(exe, ver, src):
        MMSEQS_INFO.update(exe=str(exe), version=ver, source=src, attempts=attempts, cpu_variants=variants)
        log(f"MMseqs2 ready: version {ver} | source: {src} | {exe}")
        return str(exe)

    cands = []
    if os.environ.get("MMSEQS_EXE"):
        cands.append(("$MMSEQS_EXE", Path(os.environ["MMSEQS_EXE"])))
    if shutil.which("mmseqs"):
        cands.append(("PATH", Path(shutil.which("mmseqs"))))
    cands += [("earlier local install", inst / f"mmseqs-{v}" / "mmseqs" / "bin" / "mmseqs") for v in variants]
    for src, exe in cands:
        if exe.exists():
            _chmod_x(exe)
            ver = mmseqs_version(exe)
            if ver:
                return ok(exe, ver, src)
            attempts.append(f"{src}: {exe} exists but does not execute")
    for v in variants:
        target = inst / f"mmseqs-{v}"
        exe = target / "mmseqs" / "bin" / "mmseqs"
        tar = inst / f"mmseqs-linux-{v}.tar.gz"
        sources = []
        if cache_dir:
            cached = Path(cache_dir) / f"mmseqs-linux-{v}.tar.gz"
            if cached.exists() and cached.stat().st_size > 1_000_000:
                sources.append(("tarball cached on Drive", cached))
        sources += [(u.format(v=v), u.format(v=v)) for u in MMSEQS_SOURCES]
        for label, src in sources:
            try:
                if isinstance(src, Path):
                    shutil.copyfile(src, tar)
                else:
                    _download(src, tar)
                shutil.rmtree(target, ignore_errors=True)
                target.mkdir(parents=True, exist_ok=True)
                _extract_tar(tar, target)
                if not exe.exists():
                    found = list(target.rglob("mmseqs"))
                    exe = next((f for f in found if f.is_file()), exe)
                _chmod_x(exe)
                ver = mmseqs_version(exe)
                if not ver:
                    attempts.append(f"{label}: extracted but {exe} does not execute")
                    continue
                if cache_dir and not isinstance(src, Path):
                    try:
                        Path(cache_dir).mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(tar, Path(cache_dir) / tar.name)
                    except OSError:
                        pass
                return ok(exe, ver, f"{label}")
            except Exception as exc:
                attempts.append(f"{label}: {type(exc).__name__}: {exc}")
    conda = shutil.which("mamba") or shutil.which("conda")
    if allow_conda and conda:
        try:
            r = subprocess.run([conda, "install", "-y", "-q", "-c", "conda-forge", "-c", "bioconda", "mmseqs2"],
                               capture_output=True, text=True, timeout=1200)
            exe = shutil.which("mmseqs")
            if exe and mmseqs_version(exe):
                return ok(exe, mmseqs_version(exe), "conda (bioconda)")
            attempts.append(f"conda: exit {r.returncode}: {(r.stderr or '')[-300:]}")
        except Exception as exc:
            attempts.append(f"conda: {type(exc).__name__}: {exc}")
    if allow_apt and shutil.which("apt-get") and hasattr(os, "geteuid") and os.geteuid() == 0:
        try:
            subprocess.run(["apt-get", "update", "-qq"], capture_output=True, text=True, timeout=600)
            r = subprocess.run(["apt-get", "install", "-y", "-qq", "mmseqs2"], capture_output=True, text=True,
                               timeout=1200)
            exe = shutil.which("mmseqs")
            if exe and mmseqs_version(exe):
                return ok(exe, mmseqs_version(exe), "apt-get (Ubuntu package mmseqs2; older release)")
            attempts.append(f"apt-get: exit {r.returncode}: {(r.stderr or '')[-300:]}")
        except Exception as exc:
            attempts.append(f"apt-get: {type(exc).__name__}: {exc}")
    MMSEQS_INFO.update(exe=None, version=None, source=None, attempts=attempts, cpu_variants=variants)
    log("MMseqs2 could NOT be installed. Attempts:\n  - " + "\n  - ".join(attempts))
    return None


def find_or_install_mmseqs(bin_dir, log=print):
    """Backward-compatible wrapper: bin_dir (on Drive) is used only to cache the tarball."""
    return ensure_mmseqs(cache_dir=bin_dir, log=log)


def write_fasta(path, items):
    with open(path, "w") as f:
        for name, seq in items:
            f.write(f">{name}\n{seq}\n")


def _run_mmseqs(cmd, what):
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or "").strip().splitlines()[-25:]
        out = (r.stdout or "").strip().splitlines()[-15:]
        raise RuntimeError(f"mmseqs {what} exited with code {r.returncode}.\n--- stderr (tail) ---\n" +
                           "\n".join(err) + "\n--- stdout (tail) ---\n" + "\n".join(out))
    return time.time() - t0


def _items_key(*parts):
    import hashlib
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, (list, tuple)) and part and isinstance(part[0], tuple):
            for name, seq in part:
                h.update(f"{name}\t{seq}\n".encode())
        else:
            h.update(repr(part).encode())
    return h.hexdigest()[:16]


def _threads(threads):
    return int(threads or os.cpu_count() or 2)


def mmseqs_cluster(exe, items, workdir, min_seq_id=0.3, coverage=0.5, threads=None, log=print):
    """easy-cluster run on LOCAL disk; the result TSV is copied to `workdir` (Drive) and
    re-used on later runs with identical input + parameters.  Returns {member: representative}."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    key = _items_key(items, min_seq_id, coverage, "cluster-v2")
    res = workdir / f"s2_cluster_{key}.tsv"
    if not res.exists():
        import tempfile
        with tempfile.TemporaryDirectory(dir=local_scratch("mmseqs_runs")) as tmp:
            tmp = Path(tmp)
            write_fasta(tmp / "s2.fasta", items)
            sec = _run_mmseqs([exe, "easy-cluster", tmp / "s2.fasta", tmp / "s2clu", tmp / "tmp", "--min-seq-id",
                               min_seq_id, "-c", coverage, "--cov-mode", "0", "--threads", _threads(threads),
                               "-v", "2"], "easy-cluster")
            shutil.copyfile(tmp / "s2clu_cluster.tsv", str(res) + ".part")
            os.replace(str(res) + ".part", res)
        log(f"MMseqs2 easy-cluster: {len(items)} sequences in {sec:.0f}s -> {res.name}")
    else:
        log(f"MMseqs2 easy-cluster: re-using {res.name}")
    df = pd.read_csv(res, sep="\t", header=None, names=["rep", "member"], dtype=str)
    clu = dict(zip(df.member, df.rep))
    missing = [n for n, _ in items if n not in clu]
    if missing:
        log(f"MMseqs2 easy-cluster: {len(missing)} sequences absent from the output (kept as singletons)")
        clu.update({n: n for n in missing})
    return clu


def mmseqs_best_hits(exe, queries, targets, workdir, min_seq_id=0.3, coverage=0.5, threads=None, log=print):
    """easy-search (queries vs targets) on LOCAL disk; best hit per query by identity."""
    cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue"]
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    key = _items_key(queries, targets, min_seq_id, coverage, "search-v2")
    res = workdir / f"hits_{key}.m8"
    if not res.exists():
        import tempfile
        with tempfile.TemporaryDirectory(dir=local_scratch("mmseqs_runs")) as tmp:
            tmp = Path(tmp)
            write_fasta(tmp / "q.fasta", queries)
            write_fasta(tmp / "t.fasta", targets)
            sec = _run_mmseqs([exe, "easy-search", tmp / "q.fasta", tmp / "t.fasta", tmp / "hits.m8", tmp / "tmp",
                               "--min-seq-id", min_seq_id, "-c", coverage, "--cov-mode", "0", "--threads",
                               _threads(threads), "-v", "2", "--format-output", ",".join(cols)], "easy-search")
            out = tmp / "hits.m8"
            if not out.exists():
                out.write_text("")
            shutil.copyfile(out, str(res) + ".part")
            os.replace(str(res) + ".part", res)
        log(f"MMseqs2 easy-search: {len(queries)} queries vs {len(targets)} targets in {sec:.0f}s")
    if res.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(res, sep="\t", header=None, names=cols, dtype={"query": str, "target": str})
    return df.sort_values("fident", ascending=False).drop_duplicates("query")


def mmseqs_selftest(exe, log=print):
    """Tiny end-to-end check (3 sequences; two identical) -- proves install + local tmp work."""
    import tempfile
    s = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWEAEIGGQ"
    items = [("seqA", s), ("seqB", s), ("seqC", "GSHMSLFDFFKNKGSAAATAPKEAVPTNKEEAPKAGEEKKEEEPKVEGSAPAAEAKPEEKKEAEKPE")]
    with tempfile.TemporaryDirectory(dir=local_scratch("mmseqs_selftest")) as tmp:
        clu = mmseqs_cluster(exe, items, tmp, 0.3, 0.5, log=log)
    ok = clu.get("seqA") == clu.get("seqB") and clu.get("seqC") != clu.get("seqA")
    log(f"MMseqs2 self-test {'PASSED' if ok else 'FAILED'}: {clu}")
    return ok


def kmer_similarity(queries, targets, k=5, max_posting=2000, min_shared=0.3):
    """APPROXIMATE fallback: fraction of query k-mers shared with the best target."""
    index = defaultdict(list)
    for t, (name, seq) in enumerate(targets):
        for km in {seq[i:i + k] for i in range(len(seq) - k + 1)}:
            index[km].append(t)
    best = {}
    for name, seq in queries:
        kms = {seq[i:i + k] for i in range(len(seq) - k + 1)}
        if not kms:
            continue
        cnt = defaultdict(int)
        for km in kms:
            post = index.get(km, ())
            if len(post) > max_posting:
                continue
            for t in post:
                cnt[t] += 1
        if cnt:
            t, c = max(cnt.items(), key=lambda kv: kv[1])
            frac = c / len(kms)
            if frac >= min_shared:
                best[name] = (targets[t][0], frac)
    return best


def kmer_cluster(items, k=5, min_shared=0.5):
    """APPROXIMATE greedy clustering fallback (connected components of high k-mer overlap)."""
    names = [n for n, _ in items]
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    index = defaultdict(list)
    sets = [{s[i:i + k] for i in range(len(s) - k + 1)} for _, s in items]
    for t, kms in enumerate(sets):
        for km in kms:
            index[km].append(t)
    for q, kms in enumerate(sets):
        if not kms:
            continue
        cnt = defaultdict(int)
        for km in kms:
            post = index[km]
            if len(post) > 2000:
                continue
            for t in post:
                if t != q:
                    cnt[t] += 1
        for t, c in cnt.items():
            if c / len(kms) >= min_shared:
                a, b = find(names[q]), find(names[t])
                if a != b:
                    parent[a] = b
    return {n: find(n) for n in names}


# ----------------------------------------------------------------------------
# Grouped split
# ----------------------------------------------------------------------------

def grouped_split(df, group_cols, fractions, seed):
    """Union-find groups over the given columns (e.g. pdb_id + sequence cluster);
    whole groups are assigned to splits to approximate the chain fractions."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for _, r in df.iterrows():
        nodes = [f"{c}:{r[c]}" for c in group_cols]
        for n in nodes[1:]:
            union(nodes[0], n)
    comp = df.apply(lambda r: find(f"{group_cols[0]}:{r[group_cols[0]]}"), axis=1)
    df = df.copy()
    df["split_group"] = comp
    sizes = df.groupby("split_group").size()
    rng = np.random.default_rng(seed)
    order = sizes.index.to_numpy()[rng.permutation(len(sizes))]
    n = len(df)
    targets = {k: v * n for k, v in fractions.items()}
    assigned = {k: 0 for k in fractions}
    group_split = {}
    names = list(fractions)  # e.g. ['validation', 'calibration', 'fit']; last one absorbs the rest
    for g in order:
        s = sizes[g]
        placed = False
        for k in names[:-1]:
            if assigned[k] + s <= targets[k] * 1.02 or (assigned[k] == 0 and s <= targets[k] * 1.5):
                if assigned[k] < targets[k]:
                    group_split[g] = k
                    assigned[k] += s
                    placed = True
                    break
        if not placed:
            group_split[g] = names[-1]
            assigned[names[-1]] += s
    df["split"] = df["split_group"].map(group_split)
    return df
