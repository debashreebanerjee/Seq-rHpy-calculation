"""Stage bookkeeping: project/state/stages.json records which stages are finished.

A stage that finished is never run again (its outputs are on disk) unless you ask for it with
`--redo-from <stage>` (that stage and every later one are reset).  A stage that raised an error writes
project/state/FAILED (with the traceback); follow-up jobs then stop instead of looping on the error.
"""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path


class State:
    def __init__(self, project_root):
        self.dir = Path(project_root) / "state"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "stages.json"
        self.failed = self.dir / "FAILED"
        self.complete = self.dir / "COMPLETE"
        self.lock = self.dir / "RUNNING.lock"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    # -- persistence -------------------------------------------------------------------------------------
    def _save(self):
        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True, default=str))
        os.replace(tmp, self.path)

    # -- queries -----------------------------------------------------------------------------------------
    def is_done(self, stage):
        return self.data.get(stage, {}).get("status") in ("done", "skipped")

    def get(self, stage):
        return self.data.get(stage, {})

    # -- updates -----------------------------------------------------------------------------------------
    def start(self, stage):
        d = self.data.setdefault(stage, {})
        d.update(status="running", started_at=time.strftime("%Y-%m-%d %H:%M:%S"), job_id=job_id(),
                 host=socket.gethostname())
        d["attempts"] = int(d.get("attempts", 0)) + 1
        self._save()

    def done(self, stage, seconds, info=None, status="done"):
        d = self.data.setdefault(stage, {})
        d.update(status=status, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(seconds, 1),
                 job_id=job_id())
        if info is not None:
            d["info"] = info
        self._save()

    def interrupted(self, stage, why):
        d = self.data.setdefault(stage, {})
        d.update(status="incomplete", note=why, at=time.strftime("%Y-%m-%d %H:%M:%S"))
        self._save()

    def fail(self, stage, tb):
        d = self.data.setdefault(stage, {})
        d.update(status="failed", failed_at=time.strftime("%Y-%m-%d %H:%M:%S"), job_id=job_id())
        self._save()
        self.failed.write_text(f"stage: {stage}\njob: {job_id()}\ntime: {time.ctime()}\n\n{tb}")

    def reset_from(self, order, stage):
        if stage not in order:
            raise KeyError(f"unknown stage {stage!r}; see `python -m rhpy_hpc.driver stages`")
        for s in order[order.index(stage):]:
            self.data.pop(s, None)
        self._save()
        for p in (self.complete,):
            if p.exists():
                p.unlink()

    def clear_failed(self):
        if self.failed.exists():
            self.failed.unlink()

    # -- single-run lock (two jobs must never work on the same project at once) ---------------------------
    def acquire_lock(self):
        if self.lock.exists():
            info = self.lock.read_text().split()
            other = info[0] if info else ""
            if other and other != job_id() and job_alive(other):
                raise RuntimeError(f"another job ({other}) is running this project (lock {self.lock}). "
                                   "Wait for it, or cancel it and delete the lock file.")
        self.lock.write_text(f"{job_id()} {socket.gethostname()} {time.ctime()}\n")

    def release_lock(self):
        try:
            if self.lock.exists() and self.lock.read_text().split()[0] == job_id():
                self.lock.unlink()
        except Exception:
            pass


def job_id():
    return os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID") or f"pid{os.getpid()}"


def job_alive(jid):
    """True if the scheduler still knows the job as running/pending (best effort)."""
    import shutil
    import subprocess
    if jid.startswith("pid"):
        try:
            os.kill(int(jid[3:]), 0)
            return True
        except Exception:
            return False
    try:
        if shutil.which("squeue"):
            r = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%T"], capture_output=True, text=True, timeout=30)
            return r.returncode == 0 and r.stdout.strip() in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING")
        if shutil.which("qstat"):
            r = subprocess.run(["qstat", jid], capture_output=True, text=True, timeout=30)
            return r.returncode == 0 and " R " in r.stdout
    except Exception:
        return False
    return False
