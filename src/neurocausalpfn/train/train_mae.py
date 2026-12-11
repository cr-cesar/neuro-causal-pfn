"""Arm D training: vascular-constrained Hi-End MAE pretraining.

Self-supervised masked-autoencoding on binary lesion masks: 75% of the patches
are hidden in contiguous blocks and the model reconstructs them under a
lesion-weighted BCE. After pretraining, the encoder is the frozen representation
for the downstream CausalPFN (E9c); encode_z exports the latent.

Switches (Phase 1b, F6; the defaults are Phase 1's E9c):
- ``data.input``: "lesion" (binary lesion masks, the default), "disconnectome"
  (the graded map, same loss) or "both" (two channels, lesion first);
- ``model.pooling``: "mean" (default) or "flatten" token pooling for the export
  ("cls" is refused: this ViT has no CLS token);
- ``model.latent_projection``: True (default) passes the pooled token through
  ``to_latent``. ``to_latent`` is not part of the training forward, so it is
  never trained, and the run stops before training with an explanation. Set it
  to False to export the pooled tokens themselves (as the F2 re-read did).

Phase 1b V9 switches (defaults unchanged, so Phase 1's E9c is unchanged):
- ``model.block``: ``[1, 1, 1]`` hides patches independently, i.e. random
  masking (He et al., 2022); Phase 1 hid contiguous 2x2x2 blocks;
- ``train.loss``: "bce" (Phase 1's lesion-weighted BCE) or "mse" (the
  squared error on hidden patches of He et al., ``mae.losses.masked_mse``);
- ``train.keep``: "last" (Phase 1: the final epoch) or "best", the Phase 1b
  checkpoint rule (approved 11 Dec 2026, ``utils.checkpoint_rule``): the
  images given are split 90 / 10 before training from the recorded seed
  ``data.inner_seed`` (default: the run's seed), refusing any image held out
  under amendment A5; the model trains on the 90 % and keeps the epoch with
  the lowest masked loss (its training objective) on the 10 %, the masks
  drawn from a fixed seed, the same every epoch, so epochs are compared on
  the same hidden patches.
Every epoch's train and validation loss is written to ``history_mae.json``.

Every checkpoint carries the provenance of utils.provenance; the export path
is checked by utils.trained_check.
"""
import os
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..data.nifti_dataset import LesionMaskDataset, PairedLesionDisconnectomeDataset
from ..data.paths import disconnectome_root, lesion_root, set_tier
from ..mae.losses import masked_lesion_bce, masked_mse
from ..mae.model import HiEndMAE3D
from ..utils.checkpoint_rule import (InnerSelection, dataset_names, fixed_rng, inner_split,
                                     write_inner_files)
from ..utils.logging_utils import get_logger
from ..utils.provenance import checkpoint_provenance, run_provenance
from ..utils.runtime import (autocast_ctx, log_runtime, make_grad_scaler,
                             make_loader, optim_step, resolve_device, use_amp)
from ..utils.seed import set_seed
from ..utils.trained_check import (ParamChangeTracker, UntrainedExportError,
                                   assert_export_trained, check_export_reached,
                                   example_inputs)

log = get_logger()


def prototype_config() -> Dict:
    return {
        "seed": 0,
        "out_dir": "outputs/mae_prototype",
        "export": False,
        "data": {"root": None, "lesion_root": None, "disconnectome_root": None,
                 "input": "lesion", "resolution": [24, 28, 24], "n_synth": 16, "val_frac": 0.25},
        "model": {"patch": 4, "embed_dim": 64, "depth": 4, "heads": 4, "decoder_dim": 32,
                  "decoder_depth": 2, "decoder_heads": 4, "zdim": 16, "mask_ratio": 0.75,
                  "block": [2, 2, 2], "pooling": "mean", "latent_projection": True},
        "train": {"batch_size": 4, "epochs": 3, "lr": 1e-3, "lesion_weight": 10.0},
        "device": "cpu",
    }


def full_config() -> Dict:
    return {
        "seed": 0,
        "out_dir": "outputs/mae_full",
        "export": True,
        # input: "lesion" (binary masks under root), "disconnectome" (graded
        # maps under disconnectome_root) or "both" (two channels, lesion first)
        "data": {"root": lesion_root(), "lesion_root": lesion_root(),
                 "disconnectome_root": disconnectome_root(), "input": "lesion",
                 "resolution": [96, 112, 96], "n_synth": 0, "val_frac": 0.1},
        # pooling / latent_projection: the export readout (see the module doc)
        "model": {"patch": 16, "embed_dim": 384, "depth": 12, "heads": 6, "decoder_dim": 192,
                  "decoder_depth": 8, "decoder_heads": 6, "zdim": 50, "mask_ratio": 0.75,
                  "block": [2, 2, 2], "pooling": "mean", "latent_projection": True},
        "train": {"batch_size": 8, "epochs": 100, "lr": 1.5e-4, "lesion_weight": 10.0},
        "device": "auto",
        "amp": True,
        "num_workers": 4,
    }


def _split(n: int, val_frac: float, seed: int):
    idx = np.random.default_rng(seed).permutation(n)
    n_val = int(val_frac * n)
    if n_val < 1:
        return idx, idx
    return idx[n_val:], idx[:n_val]


LOSSES = ("bce", "mse")


def _step(model, vol, lesion_weight, device, train, opt=None, scaler=None, amp=False,
          loss_name: str = "bce") -> float:
    vol = vol.to(device)
    with autocast_ctx(device, amp):
        pred, mask = model(vol)
        target = model.patchify(vol)
        if loss_name == "mse":
            loss = masked_mse(pred, target, mask)
        else:
            loss = masked_lesion_bce(pred, target, mask, lesion_weight)
    if train:
        optim_step(loss, opt, scaler)
    return float(loss.detach())


MAE_INPUTS = ("lesion", "disconnectome", "both")


def build_mae_dataset(cfg: Dict, in_shape):
    """The training images for ``cfg['data']['input']``; returns (dataset,
    in_channels). "lesion" is Phase 1's dataset, unchanged."""
    d = cfg["data"]
    inp = d.get("input", "lesion")
    if inp == "lesion":
        return LesionMaskDataset(root=d.get("root"), in_shape=in_shape,
                                 n_synth=d["n_synth"], seed=cfg["seed"], binarize=True), 1
    if inp == "disconnectome":
        return LesionMaskDataset(root=d.get("disconnectome_root"), in_shape=in_shape,
                                 n_synth=d["n_synth"], seed=cfg["seed"], binarize=False), 1
    if inp == "both":
        return PairedLesionDisconnectomeDataset(
            lesion_root=d.get("lesion_root"), disconnectome_root=d.get("disconnectome_root"),
            in_shape=in_shape, n_synth=d["n_synth"], seed=cfg["seed"], stack_channels=True), 2
    raise ValueError(f"data.input must be one of {MAE_INPUTS}, got {inp!r}")


def run_mae(cfg: Dict):
    m = cfg["model"]
    if m.get("latent_projection", True):
        # to_latent is not called by HiEndMAE3D.forward, so no training loss can
        # reach it: stop here instead of after the GPU hours (Phase 1's E9c)
        raise UntrainedExportError(
            "the masked autoencoder's to_latent projection is never trained (forward() does "
            "not use it), so exporting through it gives an untrained latent, as in Phase 1's "
            "E9c. Set model.latent_projection = False to export the pooled encoder tokens "
            "(model.pooling 'mean' or 'flatten').")
    loss_name = str(cfg["train"].get("loss", "bce"))
    keep = str(cfg["train"].get("keep", "last"))
    if loss_name not in LOSSES:
        raise ValueError(f"train.loss must be one of {LOSSES}, got {loss_name!r}")
    if keep not in ("last", "best"):
        raise ValueError(f"train.keep must be 'last' or 'best', got {keep!r}")
    set_seed(cfg["seed"])
    device = resolve_device(cfg)
    amp = use_amp(cfg, device)
    scaler = make_grad_scaler(amp)
    workers = int(cfg.get("num_workers", 0))
    in_shape = tuple(cfg["data"]["resolution"])
    dataset, in_channels = build_mae_dataset(cfg, in_shape)
    split_rec = None
    if keep == "best":
        names = dataset_names(dataset)
        tr_idx, va_idx, split_rec = inner_split(names, cfg["data"].get("inner_seed", cfg["seed"]),
                                                cfg["data"].get("val_frac", 0.1), cfg.get("held_out"))
        write_inner_files(cfg["out_dir"], "mae", names, va_idx, tr_idx)
    else:
        tr_idx, va_idx = _split(len(dataset), cfg["data"].get("val_frac", 0.1), cfg["seed"])
    train_loader = make_loader(Subset(dataset, tr_idx), cfg["train"]["batch_size"], True, device, workers,
                               drop_single_last=(keep == "best"))   # Phase 1b (V9): no batch of one
    val_loader = make_loader(Subset(dataset, va_idx), cfg["train"]["batch_size"], False, device, workers)
    log.info("masking blocks %s, loss %s, checkpoint kept: %s epoch", list(m["block"]), loss_name, keep)
    log.info("Hi-End MAE (Arm D): %d images (%s, input %s), resolution %s, patch %d, grid %s, mask_ratio %.2f, "
             "readout %s%s, %d train / %d val",
             len(dataset), "synthetic" if dataset.synthetic else "real",
             cfg["data"].get("input", "lesion"), in_shape, m["patch"],
             _grid_str(in_shape, m["patch"]), m["mask_ratio"], m.get("pooling", "mean"),
             " + to_latent" if m.get("latent_projection", True) else "", len(tr_idx), len(va_idx))

    log_runtime("Hi-End MAE", device, amp)
    model = HiEndMAE3D(in_shape=in_shape, patch=m["patch"], embed_dim=m["embed_dim"],
                       depth=m["depth"], heads=m["heads"], decoder_dim=m["decoder_dim"],
                       decoder_depth=m["decoder_depth"], decoder_heads=m["decoder_heads"],
                       zdim=m["zdim"], mask_ratio=m["mask_ratio"], block=tuple(m["block"]),
                       in_channels=in_channels, pooling=m.get("pooling", "mean"),
                       latent_projection=bool(m.get("latent_projection", True))).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])

    epochs = cfg["train"]["epochs"]
    prov = run_provenance(cfg, epochs)
    selection = None
    if keep == "best":
        prov["inner_split"] = split_rec
        selection = InnerSelection(cfg["out_dir"], "mae", split_rec, bool(cfg.get("keep_every_epoch", False)))
    tracker = ParamChangeTracker(model)
    example = example_inputs(dataset, va_idx, positions=(0,), device=device)
    what = f"the MAE latent ({model.pooling} pooling)"
    os.makedirs(cfg["out_dir"], exist_ok=True)
    # keep "last": mae.pt is the final epoch (Phase 1). keep "best": mae.pt is
    # the lowest-validation epoch and mae_last.pt the final one.
    ckpt_path = os.path.join(cfg["out_dir"], "mae.pt")
    last_path = ckpt_path if keep == "last" else os.path.join(cfg["out_dir"], "mae_last.pt")
    lw = cfg["train"]["lesion_weight"]
    best_val, best_epoch, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        last = np.mean([_step(model, vol, lw, device, True, opt, scaler, amp, loss_name)
                        for vol in train_loader])
        if epoch == 0:
            check_export_reached(model, example, what)
        model.eval()
        if keep == "best":
            with torch.no_grad(), fixed_rng(selection.rng_seed, device):   # the same hidden patches every epoch
                vt = [_step(model, vol, lw, device, False, amp=amp, loss_name=loss_name) for vol in val_loader]
        else:
            with torch.no_grad(), torch.random.fork_rng(devices=_cuda(device)):
                vt = [_step(model, vol, lw, device, False, amp=amp, loss_name=loss_name) for vol in val_loader]
        val = float(np.mean(vt)) if vt else float(last)
        rec = {"epoch": epoch + 1, "loss": loss_name, "train": float(last), "val": val}
        history.append(rec)
        _write_history(cfg["out_dir"], history)
        log.info("epoch %d/%d  train=%.4f  val=%.4f", epoch + 1, cfg["train"]["epochs"], rec["train"], val)
        trained = tracker.trained(model)
        ckpt = {"epoch": epoch, "state_dict": model.state_dict(), "cfg": cfg, "zdim": m["zdim"],
                "input": cfg["data"].get("input", "lesion"), "in_channels": in_channels,
                "pooling": model.pooling, "latent_projection": model.latent_projection,
                "loss": loss_name, "keep": keep, "val": val,
                "provenance": checkpoint_provenance(prov, epoch + 1),
                "trained_params": sorted(trained)}
        if keep == "best":
            is_best = selection.update(epoch, val)
            ckpt["checkpoint_rule"] = selection.record()
            torch.save(ckpt, last_path)
            if selection.keep_every_epoch:
                torch.save(ckpt, selection.epoch_path(epoch))
            if is_best:
                best_val, best_epoch = val, epoch
                torch.save(dict(ckpt, best_val=val), ckpt_path)
            selection.write()
            continue
        torch.save(ckpt, last_path)
        if val < best_val:
            best_val, best_epoch = val, epoch
    log.info("checkpoint at %s", ckpt_path)

    if keep == "best":
        best = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best["state_dict"])
        trained = set(best["trained_params"])
        model.checkpoint_provenance = best["provenance"]
        model.checkpoint_rule = selection.record()
        log.info("kept the best epoch: %d (val %.4f)", best_epoch + 1, best_val)
    else:
        trained = tracker.trained(model)
        model.checkpoint_provenance = checkpoint_provenance(prov, len(history))
    assert_export_trained(model, example, trained, what)
    model.trained_parameter_names = frozenset(trained)
    if cfg.get("export"):
        _export(model, dataset, cfg, device)
    return model, history


def _cuda(device):
    return [torch.cuda.current_device()] if str(device).startswith("cuda") and torch.cuda.is_available() else []


def _write_history(out_dir, history):
    import json

    with open(os.path.join(out_dir, "history_mae.json"), "w") as f:
        json.dump(history, f, indent=1)


def _grid_str(in_shape, patch):
    return f"{in_shape[0] // patch}x{in_shape[1] // patch}x{in_shape[2] // patch}"


def _export(model, dataset, cfg, device):
    loader = make_loader(dataset, cfg["train"]["batch_size"], False, device, 0)
    model.eval()
    codes = []
    with torch.no_grad():
        for vol in loader:
            vol = vol[0] if isinstance(vol, (list, tuple)) else vol
            codes.append(model.encode_z(vol.to(device)).cpu().numpy())
    path = os.path.join(cfg["out_dir"], "latents_mae.npz")
    np.savez(path, Z=np.concatenate(codes, axis=0))
    log.info("representation exported to %s", path)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="prototype", choices=["prototype", "full"])
    ap.add_argument("--data-tier", default=None, choices=["trial", "full"],
                    help="cohort tier: 'trial' (data/Trial data) or 'full' (data/Full data)")
    ap.add_argument("--mask-ratio", type=float, default=None, help="fraction of patches masked")
    ap.add_argument("--lesion-weight", type=float, default=None, help="up-weight for lesion-bearing patches")
    ap.add_argument("--input", default=None, choices=list(MAE_INPUTS), help="which map(s) the MAE reads")
    ap.add_argument("--pooling", default=None, choices=["mean", "flatten"], help="token pooling for the export")
    ap.add_argument("--no-latent-projection", action="store_true",
                    help="export the pooled tokens instead of the (untrained) to_latent projection")
    args = ap.parse_args()
    if args.data_tier is not None:
        set_tier(args.data_tier)
    cfg = prototype_config() if args.mode == "prototype" else full_config()
    if args.mask_ratio is not None:
        cfg["model"]["mask_ratio"] = args.mask_ratio
    if args.lesion_weight is not None:
        cfg["train"]["lesion_weight"] = args.lesion_weight
    if args.input is not None:
        cfg["data"]["input"] = args.input
    if args.pooling is not None:
        cfg["model"]["pooling"] = args.pooling
    if args.no_latent_projection:
        cfg["model"]["latent_projection"] = False
    run_mae(cfg)
