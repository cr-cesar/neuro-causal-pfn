"""What an encoder checkpoint records about how it was made (Phase 1b, F6).

Phase 1 encoder checkpoints kept the config and the index of the last epoch,
but not the commit of the code that trained them, whether that tree had local
changes, how many epochs were planned, or which label file was read. Reading a
run back (the F0 check) then needed the machine, the clone and its git state.
Every encoder trainer now stores, in each checkpoint it writes:

- ``provenance``: the commit of this package and a dirty flag (tracked files
  changed since that commit; untracked files are not counted), the list of
  changed files and an md5 of ``git diff HEAD`` when dirty, the seed, the
  epochs planned and the epochs completed by the saved state, and the path and
  md5 of every label, environment or clinical file the config names;
- ``held_out`` (only when the config names it): the images the caller kept
  out of this encoder's training set and the rule that chose them (amendment
  A5: validation pseudo-fold k left out of fold k's encoder);
- ``cfg``: the full config, as before.

Nothing here reads images or patient data; the md5 of a label file identifies
the file without copying it.
"""
import datetime
import hashlib
import os
import platform
import subprocess
from typing import Dict, Optional

# config keys that name a per-image table the objective reads
LABEL_KEYS = ("outcome_csv", "env_csv", "clinical_csv")


def _package_dir() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(cwd: str, *args) -> Optional[str]:
    """stdout of a git command, or None when git is missing or fails."""
    try:
        res = subprocess.run(["git", *args], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=20, cwd=cwd)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout


def git_state(path: Optional[str] = None) -> Dict:
    """Commit and dirty flag of the git tree that holds ``path`` (default: this
    package). All values are None when the code is not in a git checkout."""
    cwd = path or _package_dir()
    commit = _git(cwd, "rev-parse", "HEAD")
    if not commit:
        return {"git_commit": None, "git_dirty": None, "git_modified": None,
                "git_diff_md5": None, "git_root": None}
    status = _git(cwd, "status", "--porcelain", "--untracked-files=no") or ""
    modified = [line[3:].strip() for line in status.splitlines() if line.strip()]
    diff_md5 = None
    if modified:
        diff = _git(cwd, "diff", "HEAD")
        diff_md5 = hashlib.md5(diff.encode()).hexdigest() if diff is not None else None
    root = _git(cwd, "rev-parse", "--show-toplevel")
    return {"git_commit": commit.strip(), "git_dirty": bool(modified),
            "git_modified": modified[:50], "git_diff_md5": diff_md5,
            "git_root": root.strip() if root else None}


def file_md5(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def label_files(cfg: Dict) -> Dict[str, Dict]:
    """Path and md5 of every label, environment or clinical table the config
    names (only the keys that are set)."""
    out: Dict[str, Dict] = {}
    for key in LABEL_KEYS:
        path = cfg.get(key)
        if not path:
            continue
        exists = os.path.isfile(path)
        out[key] = {"path": str(path), "md5": file_md5(path) if exists else None,
                    "exists": exists}
    return out


def run_provenance(cfg: Dict, epochs_planned: int, resumed_from: Optional[Dict] = None) -> Dict:
    """Taken once when a training run starts; ``checkpoint_provenance`` adds
    the epochs completed at each save."""
    import numpy as np
    import torch

    from .. import __version__

    prov = dict(git_state())
    prov.update({
        "package": "neurocausalpfn", "package_version": __version__,
        "seed": cfg.get("seed"), "epochs_planned": int(epochs_planned),
        "label_files": label_files(cfg),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "job_id": os.environ.get("JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "cuda": torch.version.cuda,
    })
    if resumed_from:
        prov["resumed_from"] = dict(resumed_from)
    if cfg.get("held_out") is not None:
        # amendment A5 (Phase 1b): the images the caller removed from this
        # encoder's training set (validation pseudo-fold k for fold k), kept
        # next to the commit and the epochs
        prov["held_out"] = dict(cfg["held_out"])
    return prov


def checkpoint_provenance(run_prov: Dict, epochs_completed: int) -> Dict:
    """The run's provenance plus the number of epochs the saved state has
    completed (for a best-validation checkpoint, the epochs up to that state)."""
    out = dict(run_prov)
    out["epochs_completed"] = int(epochs_completed)
    return out
