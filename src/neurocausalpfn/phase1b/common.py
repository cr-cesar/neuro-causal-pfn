"""Pieces shared by the Phase 1b trainers: E1-bin's encoder without the
variational part, the checkpoint chosen by the Phase 1b rule (lowest loss on
the 10 % inner split of the encoder's own training maps, approved 11 Dec
2026; ``utils.checkpoint_rule``) with its provenance and trained-parameter
set, and the per-epoch log of every loss term."""
import json
import os
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..utils.checkpoint_rule import InnerSelection
from ..utils.provenance import checkpoint_provenance
from ..vae.backbones import build_encoder_backbone

E1BIN_BACKBONE = "resnet"                       # E1-bin's (and E1's) encoder body
E1BIN_CHANNELS = (16, 32, 64, 128, 256)


class FlatEncoder(nn.Module):
    """E1-bin's encoder as a deterministic map: the residual body, its last
    feature map flattened (position kept, as in E1), one linear layer to
    ``zdim``. It is exactly the path of ``Encoder3D`` that gives the posterior
    mean, without ``fc_logvar``."""

    def __init__(self, in_channels: int = 1, channels: Sequence[int] = E1BIN_CHANNELS,
                 zdim: int = 50, in_shape: Tuple[int, int, int] = (96, 112, 96),
                 backbone: str = E1BIN_BACKBONE):
        super().__init__()
        self.body = build_encoder_backbone(backbone, in_channels, channels)
        self.body.eval()
        with torch.no_grad():
            feat = self.body(torch.zeros(1, in_channels, *in_shape))
        self.body.train()
        self.feat_shape = tuple(int(s) for s in feat.shape[1:])
        flat = 1
        for s in self.feat_shape:
            flat *= s
        self.fc = nn.Linear(flat, zdim)
        self.zdim = zdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.body(x).flatten(1))


class BestCheckpoint:
    """Keeps the checkpoint of the epoch with the lowest inner-split loss (the
    Phase 1b checkpoint rule; ``selection`` records the per-epoch losses and
    the split) and the last one, each with its provenance (commit, epochs
    completed), the rule's record and the parameters training had changed."""

    def __init__(self, out_dir: str, name: str, prov: Dict, selection: InnerSelection):
        os.makedirs(out_dir, exist_ok=True)
        self.best_path = os.path.join(out_dir, f"{name}.pt")
        self.last_path = os.path.join(out_dir, f"{name}_last.pt")
        self.prov = prov
        self.selection = selection
        self.best_val = float("inf")
        self.best_epoch: Optional[int] = None

    def update(self, epoch: int, val: float, payload: Dict, trained) -> bool:
        is_best = self.selection.update(epoch, val)
        ckpt = dict(payload)
        ckpt.update({"epoch": epoch, "val": float(val),
                     "provenance": checkpoint_provenance(self.prov, epoch + 1),
                     "checkpoint_rule": self.selection.record(),
                     "trained_params": sorted(trained)})
        torch.save(ckpt, self.last_path)
        if self.selection.keep_every_epoch:
            torch.save(ckpt, self.selection.epoch_path(epoch))
        if is_best:
            self.best_val, self.best_epoch = float(val), epoch
            ckpt["best_val"] = float(val)
            torch.save(ckpt, self.best_path)
        self.selection.write()
        return is_best

    def load_best(self, model: nn.Module, device) -> Dict:
        ckpt = torch.load(self.best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.trained_parameter_names = frozenset(ckpt["trained_params"])
        model.checkpoint_provenance = ckpt["provenance"]
        model.checkpoint_rule = self.selection.record()
        return ckpt


def write_history(out_dir: str, name: str, history) -> None:
    """Every loss term, train and validation, one record per epoch; rewritten
    each epoch so an interrupted run keeps what it has done."""
    with open(os.path.join(out_dir, f"history_{name}.json"), "w") as f:
        json.dump(history, f, indent=1)


def mean_parts(parts_list, weights) -> Dict[str, float]:
    tot = float(sum(weights)) or 1.0
    keys = parts_list[0].keys() if parts_list else []
    return {k: sum(p[k] * w for p, w in zip(parts_list, weights)) / tot for k in keys}
