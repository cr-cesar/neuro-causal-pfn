"""V9: random masking, squared error on hidden patches, best-validation
checkpoint, per-epoch log, per-fold principal-component readout; Phase 1's
E9c defaults unchanged (CPU, synthetic)."""
import json
import os

import numpy as np
import pytest
import torch

from neurocausalpfn.experiments.registry import get_experiment
from neurocausalpfn.experiments.runner import build_runs
from neurocausalpfn.mae.losses import masked_mse
from neurocausalpfn.mae.model import block_masking
from neurocausalpfn.phase1b.readout import PatchPCA
from neurocausalpfn.train.train_mae import full_config, prototype_config, run_mae


def test_masked_mse_counts_hidden_patches_only():
    pred = torch.zeros(1, 3, 4)
    target = torch.tensor([[[1.0] * 4, [2.0] * 4, [3.0] * 4]])
    mask = torch.tensor([[1.0, 0.0, 1.0]])
    assert torch.isclose(masked_mse(pred, target, mask), torch.tensor((1.0 + 9.0) / 2))


def test_unit_blocks_mask_patches_at_random():
    """block [1,1,1]: each patch is hidden on its own; 75 % hidden in every
    map; over many draws every patch is hidden about 75 % of the time, and
    neighbours are not hidden together more than chance."""
    torch.manual_seed(0)
    grid = (6, 7, 6)
    n = 252
    _, _, mask = block_masking(4000, grid, (1, 1, 1), 0.75, "cpu")
    assert torch.all(mask.sum(1) == n - round(n * 0.25))
    freq = mask.mean(0)
    assert float(freq.min()) > 0.70 and float(freq.max()) < 0.80
    # neighbouring patches along the last axis: joint rate close to independence
    a, b = mask[:, 0], mask[:, 1]
    assert abs(float((a * b).mean()) - float(a.mean() * b.mean())) < 0.02
    _, _, blk = block_masking(4000, grid, (2, 2, 2), 0.75, "cpu")
    assert float((blk[:, 0] * blk[:, 1]).mean()) > float((a * b).mean()) + 0.1   # Phase 1's blocks


def _cfg(out, **train):
    cfg = prototype_config()
    cfg.update({"out_dir": out, "device": "cpu", "amp": False})
    cfg["data"].update({"n_synth": 12, "val_frac": 0.25, "input": "disconnectome"})
    cfg["model"].update({"block": [1, 1, 1], "pooling": "flatten", "latent_projection": False})
    cfg["train"].update({"epochs": 4, "loss": "mse", "keep": "best"})
    cfg["train"].update(train)
    return cfg


def test_v9_trainer_keeps_the_best_epoch_and_logs_every_epoch(tmp_path):
    out = str(tmp_path / "v9")
    model, hist = run_mae(_cfg(out))
    best = torch.load(os.path.join(out, "mae.pt"), map_location="cpu", weights_only=False)
    last = torch.load(os.path.join(out, "mae_last.pt"), map_location="cpu", weights_only=False)
    vals = [h["val"] for h in hist]
    assert best["epoch"] == int(np.argmin(vals)) and last["epoch"] == 3
    assert best["loss"] == "mse" and best["keep"] == "best"
    assert best["provenance"]["epochs_completed"] == best["epoch"] + 1
    assert model.checkpoint_provenance["epochs_completed"] == best["epoch"] + 1
    logged = json.load(open(os.path.join(out, "history_mae.json")))
    assert [r["epoch"] for r in logged] == [1, 2, 3, 4] and all(r["loss"] == "mse" for r in logged)
    # the export is the flattened patch codes, every parameter on its path trained
    assert model.latent_dim() == model.n_patches * model.embed_dim
    assert "to_latent.weight" not in model.trained_parameter_names


def test_v9_validation_masks_are_the_same_every_epoch(tmp_path):
    """With keep 'best' the validation loss of a model that does not change is
    the same at every epoch (fixed hidden patches)."""
    from neurocausalpfn.utils.trained_check import UntrainedExportError

    out = str(tmp_path / "v9lr0")
    with pytest.raises(UntrainedExportError):           # lr 0: nothing trained, export refused
        run_mae(_cfg(out, lr=0.0, epochs=3))
    hist = json.load(open(os.path.join(out, "history_mae.json")))
    assert len(hist) == 3 and len({round(h["val"], 7) for h in hist}) == 1


def test_phase1_defaults_unchanged(tmp_path):
    cfg = full_config()
    assert cfg["model"]["block"] == [2, 2, 2] and cfg["train"].get("loss", "bce") == "bce"
    assert cfg["train"].get("keep", "last") == "last"
    out = str(tmp_path / "e9c")
    c = _cfg(out, loss="bce", keep="last", epochs=2)
    c["model"]["block"] = [2, 2, 2]
    _, hist = run_mae(c)
    ck = torch.load(os.path.join(out, "mae.pt"), map_location="cpu", weights_only=False)
    assert ck["epoch"] == 1 and not os.path.exists(os.path.join(out, "mae_last.pt"))
    with pytest.raises(ValueError):
        run_mae(_cfg(out, loss="l1"))


def test_patch_pca_fits_on_the_training_side_only(tmp_path):
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(40, 300)).astype(np.float32)
    Z[30:] += 100.0                                     # test maps far away
    pca = PatchPCA(5, seed=0).fit(Z[:30])
    assert np.allclose(pca.mean_, Z[:30].mean(0), atol=1e-4)
    out = pca.transform(Z)
    assert out.shape == (40, 5) and out.dtype == np.float32
    path = str(tmp_path / "pca.npz")
    pca.save(path, {"fold": 3})
    again = PatchPCA.load(path)
    assert np.allclose(again.transform(Z), out)
    with pytest.raises(ValueError):
        PatchPCA(50).fit(Z[:30])


def test_registry_entry():
    (spec,) = build_runs(get_experiment("V9"), "full", {})
    m = spec.meta
    assert spec.kind == "mae_pca" and m["block"] == [1, 1, 1] and m["loss"] == "mse"
    assert m["epochs"] == 32 and m["keep"] == "best" and m["input"] == "disconnectome"
    assert m["pooling"] == "flatten" and m["latent_projection"] is False and m["pca_components"] == 50


def test_v9_training_drops_a_last_batch_of_one(tmp_path):
    """11 training images at batch 5 (12 maps, 1 inner): trains without a
    batch of one; the inner map is still scored."""
    cfg = _cfg(str(tmp_path / "v9b1"), epochs=1, batch_size=5)
    cfg["data"].update({"n_synth": 12, "val_frac": 0.1})
    model, hist = run_mae(cfg)
    assert model.checkpoint_rule["inner_split"]["n_train"] == 11
    assert model.checkpoint_rule["inner_split"]["n_inner"] == 1 and np.isfinite(hist[0]["val"])
