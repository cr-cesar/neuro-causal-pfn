"""V7 and V8: the y-aware loss, the views, labels required, the 1 : 1 weight,
best-validation checkpoint, every exported layer trained (CPU, synthetic)."""
import json
import math
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("nibabel")

from neurocausalpfn.data.nifti_dataset import MissingLabelError
from neurocausalpfn.experiments.registry import get_experiment
from neurocausalpfn.experiments.runner import build_runs
from neurocausalpfn.phase1b.train_yaware import full_config, run_yaware
from neurocausalpfn.phase1b.yaware import rbf_weights, yaware_loss
from tests.phase1b_synth import CHANNELS, SHAPE, write_cohort


def _reference(z, y, sigma, tau):
    """The formula of Dufumier et al. (2021), written out with loops."""
    z = F.normalize(z, dim=1)
    n = len(z)
    total = 0.0
    for i in range(n):
        den = sum(math.exp(float(z[i] @ z[t]) / tau) for t in range(n) if t != i)
        ws = [math.exp(-float(((y[i] - y[k]) ** 2).sum()) / (2 * sigma ** 2)) for k in range(n)]
        wsum = sum(ws[k] for k in range(n) if k != i)
        for k in range(n):
            if k != i:
                total -= ws[k] / wsum * (float(z[i] @ z[k]) / tau - math.log(den))
    return total / n


def test_yaware_loss_matches_the_formula():
    torch.manual_seed(0)
    z, y = torch.randn(6, 5), torch.randn(6, 2)
    for sigma in (0.5, 1.0, 3.0):
        assert math.isclose(float(yaware_loss(z, y, sigma, 0.1)), _reference(z, y, sigma, 0.1), rel_tol=1e-4)


def test_kernel_pulls_close_labels_together():
    y = torch.tensor([[0.0], [0.1], [3.0]])
    w = rbf_weights(y, 1.0)
    assert w[0, 1] > w[0, 2] and torch.allclose(torch.diagonal(w), torch.ones(3))
    # codes aligned with the label order give a lower loss than codes against it
    good = torch.tensor([[1.0, 0.0], [0.99, 0.1], [-1.0, 0.0]])
    bad = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.99, 0.1]])
    assert yaware_loss(good, y, 1.0, 0.1) < yaware_loss(bad, y, 1.0, 0.1)


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    return write_cohort(str(tmp_path_factory.mktemp("v7"), ), n=14)


def _cfg(root, out, rebuild=False, **loss):
    cfg = full_config()
    cfg.update({"out_dir": out, "label_csv": os.path.join(root, "labels.csv"), "device": "cpu",
                "amp": False, "num_workers": 0})
    cfg["data"].update({"lesion_root": os.path.join(root, "lesions"),
                        "disconnectome_root": os.path.join(root, "disconnectomes"),
                        "resolution": list(SHAPE), "val_frac": 0.25})
    cfg["model"].update({"channels": CHANNELS, "zdim": 6, "proj_dim": 8, "rebuild": rebuild})
    cfg["train"].update({"batch_size": 4, "epochs": 3, "lr": 1e-3})
    cfg["loss"].update(loss)
    return cfg


def test_labels_are_required_and_views_cannot_move_coverage(cohort, tmp_path):
    root, _ = cohort
    cfg = _cfg(root, str(tmp_path))
    cfg["label_csv"] = None
    with pytest.raises(MissingLabelError):
        run_yaware(cfg)
    with pytest.raises(ValueError):
        run_yaware(_cfg(root, str(tmp_path), views="phase1"))


def test_v7_trains_on_maps_with_both_labels(cohort, tmp_path):
    root, _ = cohort
    out = str(tmp_path / "v7")
    model, hist = run_yaware(_cfg(root, out))
    ckpt = torch.load(os.path.join(out, "yaware.pt"), map_location="cpu", weights_only=False)
    assert ckpt["counts"] == {"n_maps": 14, "n_labelled": 12}      # ids 1 (no NIHSS) and 5 (neither) out
    vals = [h["val"]["total"] for h in hist]
    assert ckpt["epoch"] == int(np.argmin(vals))
    assert ckpt["provenance"]["epochs_completed"] == ckpt["epoch"] + 1
    assert ckpt["standardiser"]["columns"] == ["nihss", "age"]
    assert model.dec is None
    names = model.trained_parameter_names
    assert all(n in names for n, _ in model.enc_disco.named_parameters(prefix="enc_disco"))
    assert all(n in names for n, _ in model.enc_lesion.named_parameters(prefix="enc_lesion"))
    logged = json.load(open(os.path.join(out, "history_yaware.json")))
    assert all("yaware" in r and "yaware" in r["val"] for r in logged)
    assert model.encode_z(torch.zeros(2, 1, *SHAPE)).shape == (2, 6)
    # position kept: the code is a linear map of the flattened feature map, not a pooled one
    assert model.enc_disco.fc.in_features == int(np.prod(model.enc_disco.feat_shape))


def test_v8_sets_the_rebuild_weight_by_the_1_to_1_rule(cohort, tmp_path):
    root, _ = cohort
    out = str(tmp_path / "v8")
    model, hist = run_yaware(_cfg(root, out, rebuild=True, init_batches=2))
    ckpt = torch.load(os.path.join(out, "yaware_rebuild.pt"), map_location="cpu", weights_only=False)
    tw = ckpt["term_weights"]
    assert math.isclose(tw["rebuild_weight"] * tw["rebuild_init"], tw["yaware_init"], rel_tol=1e-6)
    assert ckpt["provenance"]["term_weights"]["rebuild_weight"] == tw["rebuild_weight"]
    for h in hist:
        assert h["rebuild_weight"] == tw["rebuild_weight"]                 # frozen
        assert {"yaware", "mse", "contour", "rebuild_weighted"} <= set(h)
        assert math.isclose(h["rebuild_weighted"], tw["rebuild_weight"] * (h["mse"] + h["contour"]), rel_tol=1e-3)
    assert all(n in model.trained_parameter_names for n, _ in model.dec.named_parameters(prefix="dec"))
    # a weight frozen from the pilot is used as given
    _, hist2 = run_yaware(_cfg(root, str(tmp_path / "v8b"), rebuild=True, rebuild_weight=0.5))
    assert all(h["rebuild_weight"] == 0.5 for h in hist2)


def test_registry_entries():
    for eid, rebuild in (("V7", False), ("V8", True)):
        (spec,) = build_runs(get_experiment(eid), "full", {})
        assert spec.kind == "yaware" and spec.meta["rebuild"] is rebuild
        assert spec.meta["label_columns"] == ["nihss", "age"] and spec.meta["epochs"] == 32
