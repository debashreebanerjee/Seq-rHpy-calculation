"""Google Drive <-> Kaggle file transfer (rclone), plus the environment set-up for a Kaggle notebook.

Kaggle cannot mount Google Drive.  The project folder on Drive (e.g. MyDrive/Sequence_Only_rHpy1_S2_to_S4) is
therefore mirrored on demand: every stage PULLS exactly the files it reads into a local working copy of the
project (same sub-folder layout) and PUSHES what it writes straight back to Drive (after every shard / batch,
so a Kaggle time-out loses at most one batch).  Nothing on Drive is ever deleted by this module.

Modes
  "rclone"   Kaggle (or any machine): rclone with a Google-Drive remote.  The rclone configuration comes from a
             Kaggle Secret (RCLONE_CONF = full rclone.conf text, or RCLONE_DRIVE_TOKEN = the token JSON printed by
             `rclone authorize "drive"`).
  "localdir" the "remote" is a local folder (tests, or Colab with Drive mounted at /content/drive).
  "none"     the local project folder IS the Drive folder (Colab with mounted Drive); pull/push do nothing.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

RCLONE_URL = "https://downloads.rclone.org/rclone-current-linux-amd64.zip"
DEFAULT_FLAGS = ["--transfers", "16", "--checkers", "32", "--drive-chunk-size", "64M", "--retries", "5",
                 "--low-level-retries", "20", "--drive-pacer-min-sleep", "10ms", "--drive-pacer-burst", "200",
                 "--stats", "0", "--log-level", "ERROR"]


# ----------------------------------------------------------------------------
# environment
# ----------------------------------------------------------------------------

def on_kaggle():
    return Path("/kaggle").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def kaggle_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient          # only exists on Kaggle
        return UserSecretsClient().get_secret(name)
    except Exception:                                         # noqa: BLE001
        return os.environ.get(name)


def install_rclone(bin_dir="/tmp/rclone_bin", log=print):
    """rclone binary: the one on PATH, else the official release zip (needs Kaggle 'Internet on')."""
    found = shutil.which("rclone")
    if found:
        return found
    exe = Path(bin_dir) / "rclone"
    if exe.exists():
        return str(exe)
    Path(bin_dir).mkdir(parents=True, exist_ok=True)
    zpath = Path(bin_dir) / "rclone.zip"
    log(f"downloading rclone from {RCLONE_URL}")
    urllib.request.urlretrieve(RCLONE_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith("/rclone"))
        with z.open(member) as src, open(exe, "wb") as dst:
            shutil.copyfileobj(src, dst)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    zpath.unlink()
    return str(exe)


def write_rclone_config(conf_text=None, token_json=None, remote="gdrive", path=None):
    """Write rclone.conf from the full config text or from a Drive token JSON.  Returns (config path, remote)."""
    path = Path(path or Path.home() / ".config" / "rclone" / "rclone.conf")
    path.parent.mkdir(parents=True, exist_ok=True)
    if conf_text:
        text = conf_text.strip() + "\n"
        names = [ln.strip()[1:-1] for ln in text.splitlines() if ln.strip().startswith("[") and ln.strip().endswith("]")]
        if not names:
            raise ValueError("RCLONE_CONF does not look like an rclone.conf (no [remote] section)")
        if remote not in names:
            remote = names[0]
    elif token_json:
        tok = token_json.strip()
        json.loads(tok)                                       # validate
        text = f"[{remote}]\ntype = drive\nscope = drive\ntoken = {tok}\n"
    else:
        raise ValueError("no rclone configuration: add the Kaggle Secret RCLONE_CONF (or RCLONE_DRIVE_TOKEN) and "
                         "attach it to this notebook (Add-ons -> Secrets)")
    path.write_text(text)
    path.chmod(0o600)
    return str(path), remote


# ----------------------------------------------------------------------------
# sync
# ----------------------------------------------------------------------------

class DriveSync:
    def __init__(self, local_root, remote_root, mode="rclone", rclone="rclone", config=None, log=print,
                 flags=None):
        self.local = Path(local_root)
        self.local.mkdir(parents=True, exist_ok=True)
        self.remote_root = str(remote_root).rstrip("/")
        self.mode = mode
        self.rclone = rclone
        self.config = config
        self.log = log
        self.flags = list(DEFAULT_FLAGS if flags is None else flags)
        self.n_pulled = self.n_pushed = 0

    # -- helpers -------------------------------------------------------------
    def _r(self, rel=""):
        rel = str(rel).strip("/")
        return f"{self.remote_root}/{rel}" if rel else self.remote_root

    def _run(self, args, check=True, capture=True):
        cmd = [self.rclone] + (["--config", self.config] if self.config else []) + args
        for attempt in range(3):
            p = subprocess.run(cmd, capture_output=capture, text=True)
            if p.returncode == 0 or not check:
                return p
            self.log(f"rclone failed (attempt {attempt + 1}/3): {' '.join(args[:3])} ... {p.stderr[-500:]}")
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"rclone {' '.join(args[:4])} failed: {p.stderr[-2000:]}")

    # -- listing -------------------------------------------------------------
    def lsjson(self, rel, recursive=False):
        """DataFrame(Path, Name, Size, mtime (int seconds), IsDir) of a remote folder ('' if it does not exist)."""
        cols = ["Path", "Name", "Size", "mtime", "IsDir"]
        if self.mode == "rclone":
            args = ["lsjson", self._r(rel), "--no-mimetype"] + (["-R", "--fast-list"] if recursive else [])
            p = self._run(args, check=False)
            if p.returncode != 0:
                if "directory not found" in p.stderr.lower() or "not found" in p.stderr.lower():
                    return pd.DataFrame(columns=cols)
                raise RuntimeError(f"rclone lsjson {rel}: {p.stderr[-1000:]}")
            items = json.loads(p.stdout or "[]")
            df = pd.DataFrame(items)
            if df.empty:
                return pd.DataFrame(columns=cols)
            ts = pd.to_datetime(df.ModTime, utc=True, format="ISO8601")
            # unit-safe (pandas may parse to ms or ns resolution): whole seconds since the epoch, floored
            df["mtime"] = ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")
            return df[["Path", "Name", "Size", "mtime", "IsDir"]]
        base = self._remote_local(rel)
        if not base.exists():
            return pd.DataFrame(columns=cols)
        it = base.rglob("*") if recursive else base.iterdir()
        rows = []
        for f in it:
            s = f.stat()
            rows.append(dict(Path=str(f.relative_to(base)), Name=f.name, Size=s.st_size, mtime=int(s.st_mtime),
                             IsDir=f.is_dir()))
        return pd.DataFrame(rows, columns=cols)

    def _remote_local(self, rel=""):
        if self.mode == "none":
            return self.local / str(rel).strip("/")
        return Path(self.remote_root) / str(rel).strip("/")

    def exists(self, rel):
        if self.mode == "rclone":
            parent, name = os.path.split(str(rel).strip("/"))
            ls = self.lsjson(parent)
            return bool(len(ls)) and name in set(ls.Name)
        return self._remote_local(rel).exists()

    # -- transfers -----------------------------------------------------------
    def pull(self, rels, missing_ok=True):
        """Copy files (relative paths) Drive -> local.  Unchanged files (same size and time) are skipped."""
        rels = [str(r).strip("/") for r in rels if r]
        if not rels or self.mode == "none":
            return 0
        if self.mode == "localdir":
            n = 0
            for r in rels:
                src = self._remote_local(r)
                if not src.exists():
                    if not missing_ok:
                        raise FileNotFoundError(src)
                    continue
                dst = self.local / r
                if not (dst.exists() and dst.stat().st_size == src.stat().st_size
                        and int(dst.stat().st_mtime) == int(src.stat().st_mtime)):
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    n += 1
            self.n_pulled += n
            return n
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("\n".join(rels) + "\n")
            lst = f.name
        try:
            p = self._run(["copy", self._r(), str(self.local), "--files-from", lst, "--no-traverse"] + self.flags,
                          check=False)
        finally:
            os.unlink(lst)
        self.n_pulled += len(rels)
        miss = [r for r in rels if not (self.local / r).exists()]
        if p.returncode != 0 and (not missing_ok or len(miss) < len(rels)):
            self.log(f"rclone copy: {len(miss)} of {len(rels)} requested file(s) not copied "
                     f"({'allowed' if missing_ok else 'ERROR'}): {p.stderr.strip()[-300:]}")
        if miss and not missing_ok:
            raise FileNotFoundError(f"could not copy from Drive: {miss[:5]} (re-run the cell; rclone retries)")
        return len(rels)

    def pull_dir(self, rel, include=None):
        """Copy a whole Drive folder (optionally only names matching an rclone --include pattern)."""
        if self.mode == "none":
            return
        rel = str(rel).strip("/")
        if self.mode == "localdir":
            src = self._remote_local(rel)
            if not src.exists():
                return
            import fnmatch
            files = [p for p in src.rglob("*") if p.is_file() and (include is None or fnmatch.fnmatch(p.name, include))]
            self.pull([str(Path(rel) / p.relative_to(src)) for p in files])
            return
        args = ["copy", self._r(rel), str(self.local / rel)] + (["--include", include] if include else []) + self.flags
        p = self._run(args, check=False)
        if p.returncode != 0 and "directory not found" not in p.stderr.lower():
            raise RuntimeError(f"rclone copy {rel}: {p.stderr[-1500:]}")

    def push(self, rels):
        """Copy local files (relative paths) -> Drive.  Never deletes anything on Drive."""
        rels = [str(r).strip("/") for r in rels if r and (self.local / str(r).strip("/")).exists()]
        if not rels or self.mode == "none":
            return 0
        if self.mode == "localdir":
            for r in rels:
                dst = self._remote_local(r)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.local / r, dst)
            self.n_pushed += len(rels)
            return len(rels)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("\n".join(rels) + "\n")
            lst = f.name
        try:
            self._run(["copy", str(self.local), self._r(), "--files-from", lst, "--no-traverse"] + self.flags)
        finally:
            os.unlink(lst)
        self.n_pushed += len(rels)
        return len(rels)

    def push_dir(self, rel):
        rel = str(rel).strip("/")
        base = self.local / rel
        if not base.exists():
            return 0
        return self.push([str(Path(rel) / p.relative_to(base)) for p in base.rglob("*") if p.is_file()
                          and not p.name.endswith(".tmp")])

    def rel(self, path):
        """Project-relative path of a local file."""
        return str(Path(path).resolve().relative_to(self.local.resolve()))

    def drop_local(self, rels):
        """Delete LOCAL copies only (never Drive), to keep the Kaggle disk small."""
        if self.mode == "none":
            return
        for r in rels:
            p = self.local / str(r).strip("/")
            if p.exists() and p.is_file():
                p.unlink()


def connect(local_root, remote_root, mode=None, log=print):
    """Create a DriveSync for this environment.

    remote_root: for rclone '<remote>:<folder on My Drive>', e.g. 'gdrive:Sequence_Only_rHpy1_S2_to_S4'
                 (only the folder part is needed; the remote name is taken from the configuration).
    """
    if mode is None:
        mode = "rclone" if on_kaggle() else ("none" if Path(str(remote_root)) == Path(str(local_root)) else "localdir")
    if mode != "rclone":
        return DriveSync(local_root, remote_root, mode=mode, log=log)
    conf = kaggle_secret("RCLONE_CONF")
    tok = None if conf else kaggle_secret("RCLONE_DRIVE_TOKEN")
    remote_name, _, folder = str(remote_root).partition(":")
    if not folder:
        remote_name, folder = "gdrive", remote_name
    cpath, remote_name = write_rclone_config(conf, tok, remote=remote_name)
    exe = install_rclone(log=log)
    s = DriveSync(local_root, f"{remote_name}:{folder.strip('/')}", mode="rclone", rclone=exe, config=cpath, log=log)
    p = s._run(["lsd", f"{remote_name}:"], check=False)
    if p.returncode != 0:
        raise RuntimeError("rclone cannot reach Google Drive -- check the RCLONE_CONF secret (token expired? "
                           f"re-run `rclone config reconnect {remote_name}:` on your computer):\n{p.stderr[-1500:]}")
    top = s.lsjson("")
    if top.empty:
        raise RuntimeError(f"Drive folder '{folder}' not found or empty for remote {remote_name}: -- check "
                           "PROJECT_FOLDER in the settings cell (it is the path below 'My Drive').")
    log(f"Google Drive connected via rclone: {remote_name}:{folder} ({len(top)} items at top level)")
    return s
