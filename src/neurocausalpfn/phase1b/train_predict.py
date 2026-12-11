"""V6 (P1): an encoder trained only to predict NIHSS (design Section 5.5).

  L = (1/|S|) sum_{i in S} ( y_i - g(f(x_i)) )^2

- x_i: the disconnectome map of image i; f: E1-bin's encoder (``FlatEncoder``,
  50 outputs); g: a linear head to one number; y_i: the standardised NIHSS of
  image i; S: the training maps that have an NIHSS (the others are not used).
- The label file is required (columns id, nihss); images without an NIHSS are
  left out and counted in the log, never given a value.
- NIHSS is standardised with the mean and SD of the training split.
- 32 epochs (``train.epochs``); the checkpoint kept follows the Phase 1b
  rule (``utils.checkpoint_rule``): the epoch with the lowest squared error
  (its whole objective) on a 10 % inner split of its labelled training maps,
  drawn before training from the recorded seed; it trains on the other 90 %;
  the exported code is f(x), the 50 numbers
  before the head, checked to be trained; every checkpoint carries the
  commit, epochs, label-file md5 and the standardisation.
"""
import os
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset

from ..utils.checkpoint_rule import InnerSelection, fixed_rng, inner_split, write_inner_files
from ..utils.logging_utils import get_logger
from ..utils.provenance import run_provenance
from ..utils.runtime import (autocast_ctx, log_runtime, make_grad_scaler,
                             optim_step, resolve_device, use_amp)
from ..utils.seed import set_seed
from ..utils.trained_check import (ParamChangeTracker, assert_export_trained,
                                   check_export_reached)
from .common import (E1BIN_BACKBONE, E1BIN_CHANNELS, BestCheckpoint, FlatEncoder,
                     mean_parts, write_history)
from .data import Phase1bMaps, list_maps, loader, map_names
from .labels import Standardiser, image_id, labelled_ids, load_label_table

log = get_logger()


def full_config() -> Dict:
    return {
        "seed": 0,
        "out_dir": "outputs/v6_predict",
        "label_csv": None,                 # required: id,nihss
        "label_columns": ["nihss"],
        "data": {"disconnectome_root": None, "resolution": [96, 112, 96], "val_frac": 0.1},
        "model": {"zdim": 50, "channels": list(E1BIN_CHANNELS), "backbone": E1BIN_BACKBONE},
        "train": {"batch_size": 8, "epochs": 32, "lr": 1e-4},
        "device": "auto",
        "amp": True,
        "num_workers": 4,
    }


class NIHSSPredictor(nn.Module):
    def __init__(self, in_shape, zdim=50, channels=E1BIN_CHANNELS, backbone=E1BIN_BACKBONE, n_out=1):
        super().__init__()
        self.enc = FlatEncoder(1, channels, zdim, in_shape, backbone)
        self.head = nn.Linear(zdim, n_out)

    def forward(self, x):
        return self.head(self.enc(x))

    def export_latent(self, x):
        return self.enc(x)

    @torch.no_grad()
    def encode_z(self, x):
        return self.enc(x)


def _labelled_dataset(cfg):
    cols = list(cfg["label_columns"])
    table = load_label_table(cfg.get("label_csv"), cols)
    paths = list_maps(cfg["data"]["disconnectome_root"])
    ids = [image_id(p) for p in paths]
    keep = labelled_ids(ids, table, cols)
    log.info("V6: %d of %d training maps have %s; the other %d are not used",
             len(keep), len(ids), "+".join(cols), len(ids) - len(keep))
    if len(keep) < 2:
        from ..data.nifti_dataset import MissingLabelError
        raise MissingLabelError(f"only {len(keep)} training maps have {cols}; cannot train")
    kept_ids = [ids[i] for i in keep]
    raw = np.array([[table[k][c] for c in cols] for k in kept_ids], dtype=np.float64)
    return kept_ids, raw, {"n_maps": len(ids), "n_labelled": len(keep)}


def run_predict(cfg: Dict):
    set_seed(cfg["seed"])
    device = resolve_device(cfg)
    amp = use_amp(cfg, device)
    scaler = make_grad_scaler(amp)
    in_shape = tuple(cfg["data"]["resolution"])
    ids, raw, counts = _labelled_dataset(cfg)
    # the checkpoint rule's inner split, over the maps this encoder trains on
    names = map_names(cfg["data"]["disconnectome_root"], ids)
    tr_idx, va_idx, split_rec = inner_split(names, cfg["data"].get("inner_seed", cfg["seed"]),
                                            cfg["data"].get("val_frac", 0.1), cfg.get("held_out"))
    std = Standardiser.fit(raw[tr_idx], cfg["label_columns"])
    y = std.transform(raw)
    dataset = Phase1bMaps(cfg["data"]["disconnectome_root"], in_shape, ids=ids, labels=y)
    workers = int(cfg.get("num_workers", 0))
    bs = cfg["train"]["batch_size"]
    train_loader = loader(Subset(dataset, tr_idx), bs, True, device, workers)
    val_loader = loader(Subset(dataset, va_idx), bs, False, device, workers)
    log_runtime("V6 NIHSS predictor", device, amp)

    m = cfg["model"]
    model = NIHSSPredictor(in_shape, m["zdim"], m["channels"], m["backbone"],
                           n_out=len(cfg["label_columns"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    epochs = int(cfg["train"]["epochs"])
    prov = run_provenance(dict(cfg, outcome_csv=cfg.get("label_csv")), epochs)
    prov["labels"] = dict(counts, standardiser=std.to_dict())
    tracker = ParamChangeTracker(model)
    example = (torch.stack([dataset[int(i)][0] for i in va_idx[:2]]).to(device),)
    prov["inner_split"] = split_rec
    write_inner_files(cfg["out_dir"], "predict", names, va_idx, tr_idx)
    selection = InnerSelection(cfg["out_dir"], "predict", split_rec, bool(cfg.get("keep_every_epoch", False)))
    keeper = BestCheckpoint(cfg["out_dir"], "predict", prov, selection)
    history = []

    def run_epoch(loader, train):
        model.train(train)
        parts, ns = [], []
        with torch.set_grad_enabled(train):
            for x, yb in loader:
                x, yb = x.to(device), yb.to(device).view(len(x), -1)
                with autocast_ctx(device, amp):
                    loss = torch.mean((model(x).float() - yb) ** 2)
                if train:
                    optim_step(loss, opt, scaler)
                parts.append({"mse_nihss": float(loss.detach()), "total": float(loss.detach())})
                ns.append(len(x))
        return mean_parts(parts, ns)

    for epoch in range(epochs):
        tr = run_epoch(train_loader, True)
        if epoch == 0:
            check_export_reached(model, example, "the V6 code f(x)")
        with fixed_rng(selection.rng_seed, device):      # the inner loss, same draws every epoch
            va = run_epoch(val_loader, False)
        rec = dict(tr, epoch=epoch + 1, val=va)
        history.append(rec)
        write_history(cfg["out_dir"], "predict", history)
        log.info("epoch %d/%d  train mse=%.4f  val mse=%.4f", epoch + 1, epochs, tr["total"], va["total"])
        keeper.update(epoch, va["total"], {"state_dict": model.state_dict(), "cfg": cfg,
                                           "standardiser": std.to_dict(), "counts": counts},
                      tracker.trained(model))
    best = keeper.load_best(model, device)
    log.info("best checkpoint: epoch %d (val mse %.4f) at %s", best["epoch"] + 1, best["val"], keeper.best_path)
    assert_export_trained(model, example, model.trained_parameter_names, "the V6 code f(x)")
    return model, history
