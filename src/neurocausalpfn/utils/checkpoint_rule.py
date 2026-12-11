"""The one checkpoint rule of Phase 1b (approved 11 Dec 2026).

    Every encoder keeps the epoch with the lowest loss on a 10 % inner split
    of its own training maps. The split is drawn with a recorded seed before
    training; the validation images are never used. The loss is the encoder's
    own training objective. The same rule applies to all runs, twins
    included, and V4's checkpoint follows it too.

What this module gives every Phase 1b trainer:

- ``inner_split``: the 90 / 10 split of the maps the trainer was given (its
  own training maps), drawn before training from a seed that is recorded.
  If the config names the images held out of this encoder (amendment A5,
  ``cfg["held_out"]["files"]``), the split refuses to start when any of them
  is among the maps, so the validation images can enter neither part. The
  record keeps the seed, the fraction, both sizes and a sha1 of each part's
  sorted file names (the names themselves go only to the run's output folder,
  never into the repository).
- ``fixed_rng``: the inner loss is computed with the random generators set to
  a seed fixed for the run (and restored afterwards, so training's own draws
  are untouched). Objectives that draw at random (the VAE's sampled code, a
  label hidden at random, an intervened code, a random mask) are then scored
  on the same draws at every epoch, so epochs are compared on equal terms.
- ``InnerSelection``: the per-epoch inner losses, the best epoch (the lowest
  loss; on a tie the earlier epoch) and, optionally, a copy of every epoch's
  state; ``record()`` is what each checkpoint and the run's
  ``checkpoint_rule_<name>.json`` keep.

The 90 % is what the encoder trains on: its training set is 10 % smaller than
the maps it was given.
"""
import contextlib
import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

RULE = ("every encoder keeps the epoch with the lowest loss on a 10 % inner split of its own "
        "training maps; the split is drawn with a recorded seed before training; the validation "
        "images are never used; the loss is the encoder's own training objective (approved 11 Dec 2026)")
INNER_FRAC = 0.1
INNER_RNG_OFFSET = 7919          # the inner loss's fixed seed is the split seed plus this


class HeldOutInSplitError(RuntimeError):
    """A validation image (amendment A5) is among the encoder's training maps."""


def _stem(name: str) -> str:
    base = os.path.basename(str(name))
    for ext in (".nii.gz", ".nii"):
        if base.endswith(ext):
            return base[: -len(ext)]
    return base


def _sha1(names: Sequence[str]) -> str:
    return hashlib.sha1("\n".join(sorted(os.path.basename(str(n)) for n in names)).encode()).hexdigest()


def dataset_names(dataset) -> List[str]:
    """The file names of a dataset's images, in index order (the index itself
    for a synthetic dataset, which has no files)."""
    n = len(dataset)
    for attr, pick in (("paths", lambda p: p), ("disco_paths", lambda p: p),
                       ("pairs", lambda p: p[0]), ("ids", lambda p: p)):
        seq = getattr(dataset, attr, None)
        if isinstance(seq, (list, tuple)) and len(seq) == n:
            return [os.path.basename(str(pick(p))) for p in seq]
    return [f"synthetic_{i:05d}" for i in range(n)]


def check_no_held_out(names: Sequence[str], held_out: Optional[Dict]) -> bool:
    """Raise if any of the held-out (validation) images is among ``names``.
    Returns True when the check could be made (the held-out file list was
    given), False otherwise."""
    if not held_out or not held_out.get("files"):
        return False
    held = {_stem(f) for f in held_out["files"]}
    clash = sorted(n for n in names if _stem(n) in held)
    if clash:
        raise HeldOutInSplitError(
            f"{len(clash)} validation image(s) held out under amendment A5 are among this "
            f"encoder's training maps (e.g. {clash[:3]}); they may enter neither part of the inner split")
    return True


def inner_split(names: Sequence[str], seed: int, frac: float = INNER_FRAC,
                held_out: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """``(train_idx, inner_idx, record)``: the encoder trains on ``train_idx``
    (90 %) and its checkpoint is chosen on ``inner_idx`` (10 %, at least one
    map). The permutation is the trainers' earlier one (``default_rng(seed)``),
    so the draw is reproducible from the recorded seed."""
    names = [str(n) for n in names]
    n = len(names)
    if n < 2:
        raise ValueError(f"{n} training map(s): the inner split needs at least 2")
    if not 0.0 < float(frac) < 1.0:
        raise ValueError(f"inner fraction must lie in (0, 1), got {frac}")
    checked = check_no_held_out(names, held_out)
    idx = np.random.default_rng(int(seed)).permutation(n)
    n_inner = max(1, int(float(frac) * n))
    inner, train = idx[:n_inner], idx[n_inner:]
    record = {"rule": RULE, "seed": int(seed), "frac": float(frac), "n_maps": n,
              "n_train": int(len(train)), "n_inner": int(len(inner)),
              "inner_files_sha1": _sha1([names[i] for i in inner]),
              "train_files_sha1": _sha1([names[i] for i in train]),
              "held_out_checked": checked,
              "held_out_n": (held_out or {}).get("n"),
              "inner_loss_rng_seed": int(seed) + INNER_RNG_OFFSET}
    return train, inner, record


def write_inner_files(out_dir: str, name: str, names: Sequence[str], inner_idx, train_idx) -> str:
    """The two parts' file names, in the run's output folder (never the repo)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"inner_split_{name}.json")
    with open(path, "w") as f:
        json.dump({"inner": sorted(str(names[i]) for i in inner_idx),
                   "train": sorted(str(names[i]) for i in train_idx)}, f, indent=1)
    return path


@contextlib.contextmanager
def fixed_rng(seed: int, device=None):
    """Run the block with torch's generators (CPU, and the GPU in use) seeded
    with ``seed``; their previous states are restored on exit."""
    devices = []
    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device)
        devices = [dev.index if dev.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        yield


class InnerSelection:
    """Per-epoch inner losses and the best epoch under the rule."""

    def __init__(self, out_dir: str, name: str, split_record: Dict, keep_every_epoch: bool = False):
        self.out_dir, self.name = out_dir, name
        self.split = dict(split_record)
        self.keep_every_epoch = bool(keep_every_epoch)
        self.losses: List[float] = []
        self.best_epoch: Optional[int] = None         # 0-based
        self.best_loss = float("inf")

    @property
    def rng_seed(self) -> int:
        return int(self.split["inner_loss_rng_seed"])

    def update(self, epoch: int, loss: float) -> bool:
        """Record epoch ``epoch``'s (0-based) inner loss; True if it is the best so far."""
        loss = float(loss)
        while len(self.losses) < epoch:
            self.losses.append(float("nan"))        # epochs before a resume
        self.losses.append(loss)
        if np.isfinite(loss) and loss < self.best_loss:
            self.best_loss, self.best_epoch = loss, int(epoch)
            return True
        return False

    def epoch_path(self, epoch: int) -> str:
        return os.path.join(self.out_dir, f"{self.name}_epoch{epoch + 1:03d}.pt")

    def record(self) -> Dict:
        return {"rule": RULE, "inner_split": dict(self.split),
                "inner_losses": [float(v) for v in self.losses],
                "best_epoch": None if self.best_epoch is None else self.best_epoch + 1,   # 1-based
                "best_inner_loss": None if self.best_epoch is None else float(self.best_loss),
                "every_epoch_saved": self.keep_every_epoch}

    def restore(self, record: Optional[Dict]) -> None:
        """Continue a resumed run's selection from its checkpoint's record."""
        if not record:
            return
        self.losses = [float(v) for v in record.get("inner_losses", [])]
        if record.get("best_epoch") is not None:
            self.best_epoch = int(record["best_epoch"]) - 1
            self.best_loss = float(record["best_inner_loss"])

    def write(self) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f"checkpoint_rule_{self.name}.json")
        with open(path, "w") as f:
            json.dump(self.record(), f, indent=1)
        return path
