"""Arm E training: conditional hierarchical VAE (DSCM).

Trains the parent-conditioned HVAE on binary lesion masks with a BCE plus soft
Dice reconstruction and the KL against the conditional prior p(z | pa_x). The
parents pa_x are the clinical covariates; E10b additionally conditions on a
one-hot environment (regime) index for iVAE-style identifiability across regimes,
and E10c adds an ARD relevance scale to the conditional prior. E10a is the plain
conditional HVAE versus the standard VAE baseline.

Phase 1b (F6):
- E10b's environment is read by image id from ``env_csv`` (columns id, env).
  Real images without it raise; Phase 1 drew a random index out of
  ``n_regimes`` per image instead, unrelated to the image.
- ``data.input``: "lesion" (binary masks, BCE plus soft Dice; the default and
  Phase 1's input), "disconnectome" (graded maps, MSE of the sigmoid output, as
  the disconnectome VAE) or "both" (two channels, lesion first, the two losses
  summed, as the early-fusion VAE).
- Every checkpoint carries the provenance of utils.provenance; the export path
  is checked by utils.trained_check.
"""
import os
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ..data.nifti_dataset import (LesionMaskDataset, PairedLesionDisconnectomeDataset,
                                  environment_indices)
from ..data.paths import disconnectome_root, lesion_root, set_tier
from ..dscm.model import ConditionalHVAE
from ..utils.logging_utils import get_logger
from ..utils.provenance import checkpoint_provenance, run_provenance
from ..utils.runtime import (autocast_ctx, log_runtime, make_grad_scaler,
                             make_loader, optim_step, resolve_device, use_amp)
from ..utils.seed import set_seed
from ..utils.trained_check import (ParamChangeTracker, assert_export_trained,
                                   check_export_reached, example_inputs)
from ..vae.losses import bce_dice_loss, kl_voxel_scale, mse_recon_loss

log = get_logger()


class _EnvWrap(Dataset):
    """Appends a per-sample one-hot environment index to (vol, clinical) for E10b."""

    def __init__(self, base, env_onehot):
        self.base = base
        self.env = env_onehot

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        vol, clin = self.base[i]
        return vol, clin, torch.from_numpy(self.env[i])


def prototype_config() -> Dict:
    return {
        "seed": 0,
        "out_dir": "outputs/dscm_prototype",
        "export": False,
        "clinical_csv": None,
        "env_csv": None,
        "data": {"root": None, "lesion_root": None, "disconnectome_root": None,
                 "input": "lesion", "resolution": [24, 28, 24], "n_synth": 16, "val_frac": 0.25},
        "model": {"group_dims": [8, 8], "channels": [16, 32, 64, 128, 256], "backbone": "cnn",
                  "use_ard": False, "multi_env": False, "n_regimes": 20},
        "train": {"batch_size": 4, "epochs": 3, "lr": 1e-3, "beta_max": 1.0, "warmup_frac": 0.2},
        "device": "cpu",
    }


def full_config() -> Dict:
    return {
        "seed": 0,
        "out_dir": "outputs/dscm_full",
        "export": True,
        "clinical_csv": None,
        "env_csv": None,              # id,env CSV: E10b's environment (required with multi_env on real images)
        # input: "lesion" (binary masks under root), "disconnectome" (graded
        # maps under disconnectome_root) or "both" (two channels, lesion first)
        "data": {"root": lesion_root(), "lesion_root": lesion_root(),
                 "disconnectome_root": disconnectome_root(), "input": "lesion",
                 "resolution": [96, 112, 96], "n_synth": 0, "val_frac": 0.1},
        "model": {"group_dims": [25, 25], "channels": [16, 32, 64, 128, 256], "backbone": "cnn",
                  "use_ard": False, "multi_env": False, "n_regimes": 20},
        "train": {"batch_size": 8, "epochs": 100, "lr": 1e-4, "beta_max": 1.0, "warmup_frac": 0.2},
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


def _beta(epoch, epochs, beta_max, warmup_frac):
    w = max(1, int(warmup_frac * epochs))
    return beta_max * min(1.0, (epoch + 1) / w)


DSCM_INPUTS = ("lesion", "disconnectome", "both")


def _reconstruction(logits, vol, inp: str):
    if inp == "lesion":
        rec, _ = bce_dice_loss(logits, vol)
        return rec
    if inp == "disconnectome":
        return mse_recon_loss(logits, vol)
    rec_l, _ = bce_dice_loss(logits[:, 0:1], vol[:, 0:1])
    return rec_l + mse_recon_loss(logits[:, 1:2], vol[:, 1:2])


def build_dscm_dataset(cfg: Dict, in_shape):
    """The training images, with their clinical parents, for
    ``cfg['data']['input']``; returns (dataset, in_channels). "lesion" is
    Phase 1's dataset, unchanged."""
    d = cfg["data"]
    inp = d.get("input", "lesion")
    common = dict(in_shape=in_shape, n_synth=d["n_synth"], seed=cfg["seed"],
                  with_clinical=True, clinical_csv=cfg.get("clinical_csv"))
    if inp == "lesion":
        return LesionMaskDataset(root=d.get("root"), binarize=True, **common), 1
    if inp == "disconnectome":
        return LesionMaskDataset(root=d.get("disconnectome_root"), binarize=False, **common), 1
    if inp == "both":
        return PairedLesionDisconnectomeDataset(
            lesion_root=d.get("lesion_root"), disconnectome_root=d.get("disconnectome_root"),
            stack_channels=True, **common), 2
    raise ValueError(f"data.input must be one of {DSCM_INPUTS}, got {inp!r}")


def _step(model, batch, multi_env, beta, device, train, opt=None, scaler=None, amp=False,
          inp: str = "lesion") -> Dict:
    if multi_env:
        vol, clin, env = batch
        pa = torch.cat([clin.float(), env.float()], dim=1).to(device)
    else:
        vol, clin = batch
        pa = clin.float().to(device)
    vol = vol.to(device)
    with autocast_ctx(device, amp):
        logits, _, kl = model(vol, pa)
        rec = _reconstruction(logits, vol, inp)
        loss = rec + beta * kl_voxel_scale(vol) * kl
    if train:
        optim_step(loss, opt, scaler)
    return {"rec": float(rec.detach()), "kl": float(kl.detach()), "total": float(loss.detach())}


def run_dscm(cfg: Dict):
    set_seed(cfg["seed"])
    device = resolve_device(cfg)
    amp = use_amp(cfg, device)
    scaler = make_grad_scaler(amp)
    workers = int(cfg.get("num_workers", 0))
    in_shape = tuple(cfg["data"]["resolution"])
    m = cfg["model"]
    multi_env = bool(m.get("multi_env", False))
    n_reg = int(m.get("n_regimes", 20))
    inp = cfg["data"].get("input", "lesion")
    base, in_channels = build_dscm_dataset(cfg, in_shape)
    pa_dim = base.clinical_dim() + (n_reg if multi_env else 0)
    env_levels = None
    if multi_env:
        labels, env_levels = environment_indices(base.ids(), cfg.get("env_csv"), n_reg,
                                                 base.synthetic, cfg["seed"])
        dataset = _EnvWrap(base, np.eye(n_reg, dtype=np.float32)[labels])
    else:
        dataset = base
    tr_idx, va_idx = _split(len(dataset), cfg["data"].get("val_frac", 0.1), cfg["seed"])
    train_loader = make_loader(Subset(dataset, tr_idx), cfg["train"]["batch_size"], True, device, workers)
    val_loader = make_loader(Subset(dataset, va_idx), cfg["train"]["batch_size"], False, device, workers)
    log.info("Conditional HVAE (Arm E): %d images (%s, input %s), resolution %s, groups %s, pa_dim %d, ard=%s, "
             "multi_env=%s%s, %d train / %d val",
             len(base), "synthetic" if base.synthetic else "real", inp, in_shape, m["group_dims"],
             pa_dim, m["use_ard"], multi_env,
             f" ({len(env_levels)} environments from env_csv)" if env_levels else "",
             len(tr_idx), len(va_idx))

    log_runtime("Conditional HVAE", device, amp)
    model = ConditionalHVAE(in_shape=in_shape, channels=tuple(m["channels"]),
                            group_dims=tuple(m["group_dims"]), pa_dim=pa_dim,
                            backbone=m["backbone"], use_ard=m["use_ard"],
                            in_channels=in_channels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])

    epochs = cfg["train"]["epochs"]
    prov = run_provenance(cfg, epochs)
    tracker = ParamChangeTracker(model)
    example = example_inputs(base, va_idx, positions=(0,), device=device)
    what = "the conditional HVAE latent"
    os.makedirs(cfg["out_dir"], exist_ok=True)
    ckpt_path = os.path.join(cfg["out_dir"], "dscm.pt")
    best_val, history = float("inf"), []
    for epoch in range(epochs):
        beta = _beta(epoch, cfg["train"]["epochs"], cfg["train"]["beta_max"], cfg["train"]["warmup_frac"])
        model.train()
        tr = [_step(model, b, multi_env, beta, device, True, opt, scaler, amp, inp=inp)
              for b in train_loader][-1]
        if epoch == 0:
            check_export_reached(model, example, what)
        model.eval()
        with torch.no_grad():
            vt = [_step(model, b, multi_env, beta, device, False, amp=amp, inp=inp)["total"]
                  for b in val_loader]
        tr["val"] = float(np.mean(vt)) if vt else tr["total"]
        history.append(tr)
        log.info("epoch %d/%d  beta=%.2f  rec=%.4f  kl=%.3f  total=%.4f  val=%.4f",
                 epoch + 1, cfg["train"]["epochs"], beta, tr["rec"], tr["kl"], tr["total"], tr["val"])
        trained = tracker.trained(model)
        torch.save({"epoch": epoch, "state_dict": model.state_dict(), "cfg": cfg,
                    "zdim": model.zdim, "pa_dim": pa_dim, "use_ard": m["use_ard"],
                    "multi_env": multi_env, "env_levels": env_levels,
                    "input": inp, "in_channels": in_channels,
                    "provenance": checkpoint_provenance(prov, epoch + 1),
                    "trained_params": sorted(trained)}, ckpt_path)
        best_val = min(best_val, tr["val"])
    log.info("checkpoint at %s", ckpt_path)

    trained = tracker.trained(model)
    assert_export_trained(model, example, trained, what)
    model.trained_parameter_names = frozenset(trained)
    model.checkpoint_provenance = checkpoint_provenance(prov, len(history))
    if cfg.get("export"):
        _export(model, base, cfg, device)
    return model, history


def _export(model, base, cfg, device):
    loader = make_loader(base, cfg["train"]["batch_size"], False, device, 0)
    model.eval()
    codes = []
    with torch.no_grad():
        for vol, _ in loader:
            codes.append(model.encode_z(vol.to(device)).cpu().numpy())
    path = os.path.join(cfg["out_dir"], "latents_dscm.npz")
    np.savez(path, Z=np.concatenate(codes, axis=0))
    log.info("representation exported to %s", path)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="prototype", choices=["prototype", "full"])
    ap.add_argument("--data-tier", default=None, choices=["trial", "full"],
                    help="cohort tier: 'trial' (data/Trial data) or 'full' (data/Full data)")
    ap.add_argument("--use-ard", action="store_true", help="add the ARD relevance scale (E10c)")
    ap.add_argument("--multi-env", action="store_true", help="condition on the environment index (E10b)")
    ap.add_argument("--n-regimes", type=int, default=None, help="number of environments for E10b")
    ap.add_argument("--clinical-csv", default=None, help="CSV with NIHSS and time_to_scan by id")
    ap.add_argument("--env-csv", default=None, help="CSV with columns id,env: E10b's environment")
    ap.add_argument("--input", default=None, choices=list(DSCM_INPUTS), help="which map(s) the model reads")
    args = ap.parse_args()
    if args.data_tier is not None:
        set_tier(args.data_tier)
    cfg = prototype_config() if args.mode == "prototype" else full_config()
    if args.use_ard:
        cfg["model"]["use_ard"] = True
    if args.multi_env:
        cfg["model"]["multi_env"] = True
    if args.n_regimes is not None:
        cfg["model"]["n_regimes"] = args.n_regimes
    if args.clinical_csv is not None:
        cfg["clinical_csv"] = args.clinical_csv
    if args.env_csv is not None:
        cfg["env_csv"] = args.env_csv
    if args.input is not None:
        cfg["data"]["input"] = args.input
    run_dscm(cfg)
