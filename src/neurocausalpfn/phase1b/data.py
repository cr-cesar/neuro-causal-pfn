"""Image datasets for the Phase 1b runs: real NIfTI files only.

Unlike the Phase 1 datasets there is no synthetic fallback: an empty or
missing folder raises, so a run can never train on made-up images or labels
by accident. Tests write small NIfTI files and a label CSV instead.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data.nifti_dataset import _list_nifti, _load_nifti
from ..data.transforms import binarize
from .labels import image_id


def list_maps(root: str) -> List[str]:
    paths = _list_nifti(root)
    if not paths:
        raise FileNotFoundError(f"no NIfTI images under {root!r}")
    return paths


class Phase1bMaps(Dataset):
    """Disconnectome maps (graded, in [0, 1]) and, with ``lesion_root``, the
    binary lesion mask of the same image id; optionally a label vector.

    Items: ``(disco[, lesion][, y])`` with ``disco`` and ``lesion`` of shape
    [1, D, H, W] and ``y`` a float vector. ``ids`` restricts and orders the
    images (default: every disconnectome map)."""

    def __init__(self, disconnectome_root: str, in_shape: Tuple[int, int, int],
                 lesion_root: Optional[str] = None, ids: Optional[Sequence[str]] = None,
                 labels: Optional[np.ndarray] = None):
        self.in_shape = tuple(int(s) for s in in_shape)
        dis = {image_id(p): p for p in list_maps(disconnectome_root)}
        les = {image_id(p): p for p in list_maps(lesion_root)} if lesion_root else None
        keep = list(ids) if ids is not None else sorted(dis)
        missing = [k for k in keep if k not in dis or (les is not None and k not in les)]
        if missing:
            raise FileNotFoundError(f"{len(missing)} image ids have no map (or no lesion mask), "
                                    f"e.g. {missing[:3]}")
        self.ids = keep
        self.disco_paths = [dis[k] for k in keep]
        self.lesion_paths = [les[k] for k in keep] if les is not None else None
        if labels is not None and len(labels) != len(keep):
            raise ValueError(f"{len(labels)} label rows for {len(keep)} images")
        self.labels = None if labels is None else torch.as_tensor(np.asarray(labels, np.float32))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        out = [torch.from_numpy(_load_nifti(self.disco_paths[i], self.in_shape).astype(np.float32)).unsqueeze(0)]
        if self.lesion_paths is not None:
            out.append(torch.from_numpy(binarize(_load_nifti(self.lesion_paths[i], self.in_shape))).unsqueeze(0))
        if self.labels is not None:
            out.append(self.labels[i])
        return tuple(out)


def map_names(root: str, ids: Sequence[str]) -> List[str]:
    """The file names of the disconnectome maps of ``ids``, in that order."""
    import os

    names = {image_id(p): os.path.basename(p) for p in list_maps(root)}
    return [names[k] for k in ids]


def split_indices(n: int, val_frac: float, seed: int):
    """Train/validation split of ``n`` images (the VAE trainer's rule)."""
    idx = np.random.default_rng(seed).permutation(n)
    n_val = int(val_frac * n)
    if n_val < 1:
        return idx, idx
    return idx[n_val:], idx[:n_val]


def loader(dataset, batch_size: int, train: bool, device, num_workers: int = 0):
    """The trainers' DataLoader settings, plus one guard: a training epoch
    whose last batch would hold a single image drops it, since batch
    normalisation cannot train on one image (it is seen again next epoch,
    because the order is reshuffled)."""
    from torch.utils.data import DataLoader

    pin = str(device).startswith("cuda")
    workers = int(num_workers) if pin else 0
    drop = bool(train) and len(dataset) % int(batch_size) == 1
    return DataLoader(dataset, batch_size=batch_size, shuffle=bool(train), num_workers=workers,
                      pin_memory=pin, persistent_workers=workers > 0, drop_last=drop)
