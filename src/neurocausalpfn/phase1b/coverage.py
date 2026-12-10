"""The trial halves as V11's targets (amendment A3).

The trials (``prior.giles_replica``) cut each map at 0.5 (a voxel counts if
it is above 0.5) and count, for each half of each of the 16 networks of each
split, how many of the half's voxels the cut map holds. V11 trains its head
on the coverage (that count divided by the half's volume) of the halves of
the networks it is given, and only on those; the other networks' halves are
never targets. The atlas masks are padded to the training grid exactly as
the maps are (``data.transforms.pad_or_crop``), so the counts are the same
voxels the trials count.
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..data.transforms import pad_or_crop


def half_masks(atlas_dir: str, networks: Dict[str, Sequence[int]],
               in_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, List[str]]:
    """``[R, D*H*W]`` float masks of the halves of ``networks`` (split ->
    network numbers 1..16) and their keys ``split:network:W1|W0`` (W1 the
    half the trials treat as the treated one, as ``load_atlas_pairs``)."""
    from ..prior.giles_replica import load_atlas_pairs

    if not networks or not any(networks.values()):
        raise ValueError("V11 needs at least one training network")
    masks, keys = [], []
    for split in sorted(networks):
        nets = sorted(int(n) for n in networks[split])
        bad = [n for n in nets if not 1 <= n <= 16]
        if bad:
            raise ValueError(f"network numbers run from 1 to 16, got {bad}")
        pairs = load_atlas_pairs(atlas_dir, split)
        for n in nets:
            pair = pairs[n]
            for mask, treat in zip(pair.masks, pair.treatments):
                m = pad_or_crop(np.asarray(mask, dtype=np.float32), in_shape)
                if m.sum() != float(np.asarray(mask).sum()):
                    raise ValueError(f"{split} network {n}: the training grid {in_shape} crops the atlas")
                masks.append(m.reshape(-1))
                keys.append(f"{split}:{n}:W{treat}")
    return np.stack(masks).astype(np.float32), keys


def held_out_networks(networks: Dict[str, Sequence[int]]) -> Dict[str, List[int]]:
    """The networks a V11 run never trains on (scored on these only)."""
    return {s: [n for n in range(1, 17) if n not in set(int(v) for v in nets)]
            for s, nets in networks.items()}
