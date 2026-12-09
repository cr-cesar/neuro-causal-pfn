"""E13a (E1-bin, Phase 1b's V1): the contour term, its registry entry, and the
checkpoint rule, on synthetic data (CPU). E1's defaults stay unchanged."""
import json
import math
import os
import tempfile

import pytest
import torch
import torch.nn.functional as F

from neurocausalpfn.experiments.registry import get_experiment
from neurocausalpfn.train.train_vae import full_config, run_vae
from neurocausalpfn.vae.losses import (contour_loss, kl_diag_gaussian, kl_voxel_scale,
                                       mse_recon_loss, soft_dice_loss, vae_loss_mse,
                                       vae_loss_mse_contour)


def test_contour_loss_is_bce_plus_dice_on_the_map_cut_at_half():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 6, 6, 6)
    target = torch.rand(2, 1, 6, 6, 6)
    y = (target > 0.5).float()
    want = F.binary_cross_entropy_with_logits(logits, y) + soft_dice_loss(logits, y)
    assert torch.allclose(contour_loss(logits, target), want)      # logit(0.5) = 0: no shift
    z = logits - math.log(0.3 / 0.7)
    y3 = (target > 0.3).float()
    assert torch.allclose(contour_loss(logits, target, 0.3),
                          F.binary_cross_entropy_with_logits(z, y3) + soft_dice_loss(z, y3))


def test_mse_contour_objective_adds_the_term_and_returns_every_part():
    torch.manual_seed(1)
    logits, target = torch.randn(2, 1, 6, 6, 6), torch.rand(2, 1, 6, 6, 6)
    mu, logvar = torch.randn(2, 5), torch.randn(2, 5) * 0.1
    total, parts = vae_loss_mse_contour(logits, target, mu, logvar, beta=0.7, w_contour=1.0)
    base, _ = vae_loss_mse(logits, target, mu, logvar, beta=0.7)
    assert torch.allclose(total, base + contour_loss(logits, target))
    assert set(parts) >= {"mse", "contour", "rec", "kl", "beta", "total"}
    assert math.isclose(parts["mse"], float(mse_recon_loss(logits, target)), rel_tol=1e-6)
    want = parts["mse"] + parts["contour"] + 0.7 * kl_voxel_scale(target) * float(kl_diag_gaussian(mu, logvar))
    assert math.isclose(parts["total"], want, rel_tol=1e-5)
    t0, _ = vae_loss_mse_contour(logits, target, mu, logvar, beta=0.7, w_contour=0.0)
    assert torch.allclose(t0, base)


def test_registry_entry_pins_e1bin_and_leaves_e1_alone():
    e13a = get_experiment("E13a")
    p = e13a.params
    assert p["disco_contour"] == 1.0 and p["select_after_warmup"] is True
    assert p["zdim"] == 50 and p["use_ard"] is False and p["fusion_mode"] == "disconnectome"
    e1 = get_experiment("E1").params
    assert "disco_contour" not in e1 and "select_after_warmup" not in e1
    cfg = full_config()
    assert not cfg["vae"].get("disco_contour") and not cfg["vae"].get("select_after_warmup")


def _cfg(out, **vae):
    cfg = full_config()
    cfg["representation"] = "disconnectome"
    cfg["out_dir"] = out
    cfg["export"] = False
    cfg["device"] = "cpu"
    cfg["data"].update({"resolution": [24, 28, 24], "n_synth": 10, "val_frac": 0.2})
    cfg["vae"].update({"epochs": 5, "batch_size": 4, "channels": [8, 8, 8, 8],
                       "zdim": 6, "warmup_frac": 0.6, "amp": False})
    cfg["vae"].update(vae)
    return cfg


def test_e1bin_trains_logs_every_term_and_selects_after_warmup():
    with tempfile.TemporaryDirectory() as out:
        _, hist = run_vae(_cfg(out, disco_contour=1.0, select_after_warmup=True))
        # every term, train and validation, in every epoch, also on disk
        for h in hist:
            assert {"mse", "contour", "kl", "beta", "total"} <= set(h)
            assert {"mse", "contour", "kl", "total"} <= set(h["val"])
        logged = json.load(open(os.path.join(out, "history_disconnectome.json")))
        assert [r["epoch"] for r in logged] == [1, 2, 3, 4, 5]
        assert logged[0]["contour"] > 0
        # warm-up = int(0.6 * 5) = 3 epochs: beta reaches 1 at epoch 3, and the
        # best checkpoint is never an epoch before it
        ckpt = torch.load(os.path.join(out, "vae_disconnectome.pt"), map_location="cpu",
                          weights_only=False)
        assert ckpt["epoch"] + 1 >= 3
        best = min(h["val"]["total"] for h in hist[2:])
        assert math.isclose(ckpt["best_val"], best, rel_tol=1e-6)
        assert ckpt["provenance"]["epochs_completed"] == ckpt["epoch"] + 1


def test_e1_default_has_no_contour_term():
    with tempfile.TemporaryDirectory() as out:
        _, hist = run_vae(_cfg(out))
        assert "contour" not in hist[0] and "mse" in hist[0]


def test_contour_refuses_the_lesion_vae():
    with tempfile.TemporaryDirectory() as out:
        cfg = _cfg(out, disco_contour=1.0)
        cfg["representation"] = "lesion"
        with pytest.raises(ValueError):
            run_vae(cfg)


def test_build_runs_carries_the_pinned_keys_only_for_e13a():
    from neurocausalpfn.experiments.runner import build_runs

    ctx = {"backbone": "resnet", "w_dice": 0.1, "dims": (50, 50), "use_ard": False,
           "fusion_mode": "disconnectome", "ranking": {}}
    (spec,) = build_runs(get_experiment("E13a"), "full", ctx)
    assert spec.meta["disco_contour"] == 1.0 and spec.meta["select_after_warmup"] is True
    for sp in build_runs(get_experiment("E1"), "full", ctx):
        assert "disco_contour" not in sp.meta and "select_after_warmup" not in sp.meta
