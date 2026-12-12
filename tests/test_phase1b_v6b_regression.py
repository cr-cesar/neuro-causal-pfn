"""V6b (amendment A2): V7's twin with only the objective changed, a squared-error
regression head on the standardised NIHSS and age (CPU, synthetic NIfTI)."""
import json
import os

import numpy as np
import pytest
import torch

pytest.importorskip("nibabel")

from neurocausalpfn.experiments.registry import get_experiment
from neurocausalpfn.experiments.runner import build_runs
from neurocausalpfn.phase1b.train_yaware import YAwareModel, full_config, run_yaware
from tests.phase1b_synth import CHANNELS, SHAPE, write_cohort


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    return write_cohort(str(tmp_path_factory.mktemp("v6b")), n=14)


def _cfg(root, out, objective, epochs=1):
    cfg = full_config()
    cfg.update({"out_dir": out, "label_csv": os.path.join(root, "labels.csv"), "device": "cpu",
                "amp": False, "num_workers": 0})
    cfg["data"].update({"lesion_root": os.path.join(root, "lesions"),
                        "disconnectome_root": os.path.join(root, "disconnectomes"),
                        "resolution": list(SHAPE), "val_frac": 0.25})
    cfg["model"].update({"channels": CHANNELS, "zdim": 6, "proj_dim": 8})
    cfg["train"].update({"batch_size": 4, "epochs": epochs, "lr": 1e-3})
    cfg["loss"]["objective"] = objective
    return cfg


def _encoder_params(model):
    return {k: v for k, v in model.state_dict().items() if k.startswith(("enc_lesion.", "enc_disco."))}


def test_v6b_trains_one_epoch_and_exports_v7s_code(cohort, tmp_path):
    root, _ = cohort
    out = str(tmp_path / "v6b")
    model, hist = run_yaware(_cfg(root, out, "regression"))
    assert len(hist) == 1 and model.objective == "regression"
    ckpt = torch.load(os.path.join(out, "regression.pt"), map_location="cpu", weights_only=False)
    assert ckpt["counts"] == {"n_maps": 14, "n_labelled": 12}      # the same labelled maps as V7
    assert ckpt["standardiser"]["columns"] == ["nihss", "age"]
    # the checkpoint rule: inner split recorded, lowest own-objective inner loss kept
    rule = ckpt["checkpoint_rule"]
    assert rule["inner_split"]["n_inner"] >= 1 and len(rule["inner_losses"]) == 1
    assert ckpt["provenance"]["inner_split"]["seed"] == 0
    # the loss is the regression term alone, logged train and inner
    logged = json.load(open(os.path.join(out, "history_regression.json")))
    assert all("mse_labels" in r and "yaware" not in r for r in logged)
    assert logged[0]["val"]["total"] == pytest.approx(logged[0]["val"]["mse_labels"])
    # both encoders are trained (each code goes through the shared head)
    names = model.trained_parameter_names
    assert all(n in names for n, _ in model.enc_disco.named_parameters(prefix="enc_disco"))
    assert all(n in names for n, _ in model.enc_lesion.named_parameters(prefix="enc_lesion"))
    assert model.dec is None and model.head[-1].out_features == 2
    # the exported code: the disconnectome encoder's outputs, V7's shape
    x = torch.zeros(3, 1, *SHAPE)
    v7 = YAwareModel(SHAPE, 6, CHANNELS, proj_dim=8).eval()
    assert model.encode_z(x).shape == v7.encode_z(x).shape == (3, 6)
    assert torch.equal(model.export_latent(x), model.enc_disco(x))


def test_v6b_and_v7_differ_only_in_the_objective(cohort, tmp_path):
    root, _ = cohort
    # same architecture: identical encoders and head structure (names, shapes,
    # parameter count; for one seed the same initial weights) except the head's
    # last layer, whose output size is 2 labels instead of V7's projection size
    torch.manual_seed(0)
    v7 = YAwareModel(SHAPE, 6, CHANNELS, proj_dim=8)
    torch.manual_seed(0)
    v6b = YAwareModel(SHAPE, 6, CHANNELS, proj_dim=8, objective="regression", n_labels=2)
    e7, e6 = _encoder_params(v7), _encoder_params(v6b)
    assert list(e7) == list(e6) and all(torch.equal(e7[k], e6[k]) for k in e7)
    n_enc = lambda m: sum(p.numel() for n, p in m.named_parameters() if n.startswith("enc_"))
    assert n_enc(v7) == n_enc(v6b)
    assert {n.split(".")[0] for n, _ in v7.named_parameters()} == \
           {n.split(".")[0] for n, _ in v6b.named_parameters()} == {"enc_lesion", "enc_disco", "head"}
    p7, p6 = dict(v7.named_parameters()), dict(v6b.named_parameters())
    assert list(p7) == list(p6)
    last = {"head.2.weight", "head.2.bias"}
    for k in p7:
        if k not in last:
            assert p7[k].shape == p6[k].shape and torch.equal(p7[k], p6[k]), k
    assert p7["head.2.weight"].shape == (8, 6) and p6["head.2.weight"].shape == (2, 6)
    assert [type(m) for m in v7.head] == [type(m) for m in v6b.head]
    n_all = lambda m: sum(p.numel() for p in m.parameters())
    assert n_all(v7) - n_all(v6b) == (8 - 2) * (6 + 1)          # only the last layer's outputs differ

    # same data: the same labelled maps, inner split, standardisation and initial encoders
    m7, _ = run_yaware(_cfg(root, str(tmp_path / "v7"), "yaware"))
    m6, _ = run_yaware(_cfg(root, str(tmp_path / "v6b"), "regression"))
    c7 = torch.load(str(tmp_path / "v7" / "yaware.pt"), map_location="cpu", weights_only=False)
    c6 = torch.load(str(tmp_path / "v6b" / "regression.pt"), map_location="cpu", weights_only=False)
    s7, s6 = c7["checkpoint_rule"]["inner_split"], c6["checkpoint_rule"]["inner_split"]
    for k in ("seed", "n_maps", "n_train", "n_inner", "inner_files_sha1", "train_files_sha1"):
        assert s7[k] == s6[k], k
    assert c7["standardiser"] == c6["standardiser"] and c7["counts"] == c6["counts"]
    # the rest of the configuration is V7's
    for sect in ("data", "train"):
        assert c7["cfg"][sect] == c6["cfg"][sect]
    assert c7["cfg"]["model"] == c6["cfg"]["model"]
    assert c7["cfg"]["label_columns"] == c6["cfg"]["label_columns"]
    assert {k: v for k, v in c7["cfg"]["loss"].items() if k != "objective"} == \
           {k: v for k, v in c6["cfg"]["loss"].items() if k != "objective"}


def test_v6b_keeps_the_a5_validation_images_out(cohort, tmp_path):
    from neurocausalpfn.utils.checkpoint_rule import HeldOutInSplitError

    root, _ = cohort
    one = sorted(os.listdir(os.path.join(root, "disconnectomes")))[0]
    cfg = _cfg(root, str(tmp_path / "clash"), "regression")
    cfg["held_out"] = {"n": 1, "files": [one]}
    with pytest.raises(HeldOutInSplitError):
        run_yaware(cfg)
    cfg = _cfg(root, str(tmp_path / "ok"), "regression")
    cfg["held_out"] = {"n": 1, "files": ["not_in_this_folder.nii.gz"]}
    run_yaware(cfg)
    ckpt = torch.load(str(tmp_path / "ok" / "regression.pt"), map_location="cpu", weights_only=False)
    assert ckpt["checkpoint_rule"]["inner_split"]["held_out_checked"] is True


def test_v6b_refuses_a_rebuild_and_unknown_objectives(cohort, tmp_path):
    root, _ = cohort
    cfg = _cfg(root, str(tmp_path), "regression")
    cfg["model"]["rebuild"] = True
    with pytest.raises(ValueError):
        run_yaware(cfg)
    with pytest.raises(ValueError):
        run_yaware(_cfg(root, str(tmp_path), "classification"))


def test_v6b_registry_entry_is_v7s_twin():
    (v7,) = build_runs(get_experiment("V7"), "full", {})
    (v6b,) = build_runs(get_experiment("V6b"), "full", {})
    assert v6b.kind == v7.kind == "yaware"
    assert v6b.meta["objective"] == "regression" and v7.meta.get("objective", "yaware") == "yaware"
    for k in ("label_columns", "zdim", "epochs", "rebuild"):
        assert v6b.meta[k] == v7.meta[k], k
