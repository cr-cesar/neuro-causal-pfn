"""Phase 1b, F6: labels required, every exported layer trained, provenance in
checkpoints, input and pooling switches.

CPU only, tiny synthetic volumes (written as NIfTI where a test needs "real"
files); no patient data.
"""
import hashlib
import os
import shutil
import subprocess

import nibabel as nib
import numpy as np
import pytest
import torch
import torch.nn as nn

from neurocausalpfn.data.nifti_dataset import (LesionMaskDataset, MissingLabelError,
                                               PairedLesionDisconnectomeDataset,
                                               _target_rows, environment_indices)
from neurocausalpfn.mae.model import HiEndMAE3D
from neurocausalpfn.utils.provenance import file_md5, git_state, label_files
from neurocausalpfn.utils.trained_check import (ParamChangeTracker, UntrainedExportError,
                                                assert_export_trained, check_export_reached,
                                                export_path_parameters)

SHAPE = (24, 28, 24)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _field(rng):
    zz, yy, xx = np.indices(SHAPE)
    c = [rng.integers(int(0.3 * s), int(0.7 * s)) for s in SHAPE]
    r = [rng.integers(3, max(4, int(0.25 * s))) for s in SHAPE]
    e = ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2
    return np.clip(1.5 - e, 0.0, 1.0).astype(np.float32)


@pytest.fixture()
def tiny_maps(tmp_path):
    """lesions/ (binary) and disconnectomes/ (graded) for 8 made-up images
    named lesion{id}_{age}_{sex}.nii.gz; returns (root, ids)."""
    les, dis = tmp_path / "lesions", tmp_path / "disconnectomes"
    les.mkdir()
    dis.mkdir()
    rng = np.random.default_rng(0)
    ids = []
    for i in range(8):
        soft = _field(rng)
        name = f"lesion{i:04d}_{50 + i}_{'M' if i % 2 else 'F'}.nii.gz"
        nib.save(nib.Nifti1Image((soft > 0.5).astype(np.float32), np.eye(4)), str(les / name))
        nib.save(nib.Nifti1Image(soft, np.eye(4)), str(dis / name))
        ids.append(f"{i:04d}")
    return tmp_path, ids


def _csv(path, header, rows):
    with open(path, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    return str(path)


def _small_vae_cfg(out_dir):
    from neurocausalpfn.train.train_vae import prototype_config

    cfg = prototype_config()
    cfg["out_dir"] = str(out_dir)
    cfg["data"]["resolution"] = list(SHAPE)
    cfg["data"]["n_synth"] = 8
    cfg["data"]["val_frac"] = 0.25
    cfg["vae"].update({"epochs": 2, "batch_size": 4, "channels": [8, 16, 32, 64], "zdim": 8})
    return cfg


# --------------------------------------------------------------------------- #
# 1. Labels required
# --------------------------------------------------------------------------- #
def test_real_images_without_label_file_raise():
    with pytest.raises(MissingLabelError, match="outcome_csv"):
        _target_rows(["0001", "0002"], None, 2, synthetic=False, seed=0)


def test_synthetic_prototype_keeps_its_seeded_label():
    # the made-up prototype images keep the Phase-1 synthetic label, unchanged
    got = _target_rows(None, None, 6, synthetic=True, seed=3)
    want = np.random.default_rng(3 + 999).integers(0, 2, 6).astype(np.float32)
    assert np.array_equal(got, want)


def test_dataset_fails_at_construction_without_labels(tiny_maps):
    root, _ = tiny_maps
    with pytest.raises(MissingLabelError):
        LesionMaskDataset(str(root / "lesions"), in_shape=SHAPE, with_target=True)
    with pytest.raises(MissingLabelError):
        PairedLesionDisconnectomeDataset(str(root / "lesions"), str(root / "disconnectomes"),
                                         in_shape=SHAPE, with_target=True)
    # without a label-needing objective nothing is asked for
    assert len(LesionMaskDataset(str(root / "lesions"), in_shape=SHAPE)) == 8


def test_label_file_must_cover_every_image(tiny_maps, tmp_path):
    root, ids = tiny_maps
    partial = _csv(tmp_path / "partial.csv", "id,outcome", [(i, 1) for i in ids[:-1]])
    with pytest.raises(MissingLabelError, match="1 of 8"):
        LesionMaskDataset(str(root / "lesions"), in_shape=SHAPE, with_target=True,
                          outcome_csv=partial)
    no_col = _csv(tmp_path / "nocol.csv", "id,nihss", [(i, 4) for i in ids])
    with pytest.raises(MissingLabelError, match="outcome"):
        LesionMaskDataset(str(root / "lesions"), in_shape=SHAPE, with_target=True,
                          outcome_csv=no_col)
    with pytest.raises(MissingLabelError, match="not found"):
        LesionMaskDataset(str(root / "lesions"), in_shape=SHAPE, with_target=True,
                          outcome_csv=str(tmp_path / "absent.csv"))
    full = _csv(tmp_path / "full.csv", "id,outcome", [(i, k % 2) for k, i in enumerate(ids)])
    ds = PairedLesionDisconnectomeDataset(str(root / "lesions"), str(root / "disconnectomes"),
                                          in_shape=SHAPE, with_target=True, outcome_csv=full)
    assert list(ds.target_vector()) == [float(k % 2) for k in range(8)]


def test_environment_required_and_stable(tmp_path):
    ids = ["a", "b", "c", "d"]
    with pytest.raises(MissingLabelError, match="env_csv"):
        environment_indices(ids, None, 20, synthetic=False, seed=0)
    env = _csv(tmp_path / "env.csv", "id,env", [("a", "siteB"), ("b", "siteA"),
                                                 ("c", "siteB"), ("d", "siteA"), ("z", "siteC")])
    idx, levels = environment_indices(ids, env, 20, synthetic=False, seed=0)
    assert levels == ["siteA", "siteB", "siteC"]          # sorted over the whole file
    assert list(idx) == [1, 0, 1, 0]
    # a fold that holds only some images keeps the same indices
    idx2, _ = environment_indices(["c", "d"], env, 20, synthetic=False, seed=0)
    assert list(idx2) == [1, 0]
    with pytest.raises(MissingLabelError, match="1 of 5"):
        environment_indices(ids + ["q"], env, 20, synthetic=False, seed=0)
    with pytest.raises(ValueError, match="n_regimes"):
        environment_indices(ids, env, 2, synthetic=False, seed=0)
    # the synthetic prototype keeps the Phase-1 seeded index, unchanged
    got, lv = environment_indices(ids, None, 5, synthetic=True, seed=4)
    assert lv is None and np.array_equal(got, np.random.default_rng(4 + 7).integers(0, 5, 4))


def test_contrastive_on_real_images_without_labels_stops_before_training(tiny_maps, tmp_path):
    from neurocausalpfn.train.train_contrastive import prototype_config, run_contrastive

    root, _ = tiny_maps
    cfg = prototype_config()
    cfg["out_dir"] = str(tmp_path / "out")
    cfg["data"].update({"lesion_root": str(root / "lesions"),
                        "disconnectome_root": str(root / "disconnectomes"), "n_synth": 0})
    with pytest.raises(MissingLabelError):
        run_contrastive(cfg)
    assert not os.path.exists(os.path.join(cfg["out_dir"], "contrastive.pt"))


def test_pns_vae_reads_the_label_file_and_records_its_md5(tiny_maps, tmp_path):
    from neurocausalpfn.train.train_vae import run_vae

    root, ids = tiny_maps
    cfg = _small_vae_cfg(tmp_path / "out")
    cfg["data"].update({"root": str(root / "lesions"), "n_synth": 0})
    cfg["vae"].update({"use_pns": True, "lambda_pns": 0.5, "epochs": 1})
    with pytest.raises(MissingLabelError):
        run_vae(cfg)
    labels = _csv(tmp_path / "y.csv", "id,outcome", [(i, k % 2) for k, i in enumerate(ids)])
    cfg["outcome_csv"] = labels
    run_vae(cfg)
    ckpt = torch.load(os.path.join(cfg["out_dir"], "vae_lesion.pt"), map_location="cpu",
                      weights_only=False)
    rec = ckpt["provenance"]["label_files"]["outcome_csv"]
    assert rec["path"] == labels and rec["md5"] == hashlib.md5(open(labels, "rb").read()).hexdigest()
    assert ckpt["cfg"]["outcome_csv"] == labels


def test_dscm_multi_env_needs_the_environment_file(tiny_maps, tmp_path):
    from neurocausalpfn.train.train_dscm import prototype_config, run_dscm

    root, ids = tiny_maps
    cfg = prototype_config()
    cfg["out_dir"] = str(tmp_path / "out")
    cfg["data"].update({"root": str(root / "lesions"), "n_synth": 0, "resolution": list(SHAPE)})
    cfg["model"].update({"multi_env": True, "n_regimes": 3, "channels": [8, 16, 32, 64],
                         "group_dims": [4, 4]})
    cfg["train"].update({"epochs": 1, "batch_size": 4})
    with pytest.raises(MissingLabelError):
        run_dscm(cfg)
    cfg["env_csv"] = _csv(tmp_path / "env.csv", "id,env",
                          [(i, "UCLH" if k < 5 else "KCH") for k, i in enumerate(ids)])
    run_dscm(cfg)
    ckpt = torch.load(os.path.join(cfg["out_dir"], "dscm.pt"), map_location="cpu",
                      weights_only=False)
    assert ckpt["env_levels"] == ["KCH", "UCLH"] and ckpt["pa_dim"] == 4 + 3
    assert "env_csv" in ckpt["provenance"]["label_files"]


# --------------------------------------------------------------------------- #
# 2. Every exported layer trained
# --------------------------------------------------------------------------- #
class _ToyExport(nn.Module):
    """forward() trains body and head; export_latent goes through ``proj``,
    which forward() never calls (the E9c pattern)."""

    def __init__(self, use_proj=True):
        super().__init__()
        self.body = nn.Linear(6, 4)
        self.head = nn.Linear(4, 1)
        self.proj = nn.Linear(4, 3)
        self.use_proj = use_proj

    def forward(self, x):
        return self.head(torch.relu(self.body(x)))

    def export_latent(self, x):
        h = torch.relu(self.body(x))
        return self.proj(h) if self.use_proj else h


def _train_one_step(model):
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(8, 6)
    opt.zero_grad()
    model(x).pow(2).mean().backward()
    opt.step()


def test_export_through_an_untrained_layer_is_refused():
    torch.manual_seed(0)
    model = _ToyExport(use_proj=True)
    tracker = ParamChangeTracker(model)
    _train_one_step(model)
    x = (torch.randn(2, 6),)
    assert set(export_path_parameters(model, x)) == {"body.weight", "body.bias",
                                                     "proj.weight", "proj.bias"}
    with pytest.raises(UntrainedExportError, match="proj.weight"):
        check_export_reached(model, x)
    with pytest.raises(UntrainedExportError, match="proj.bias"):
        assert_export_trained(model, x, tracker.trained(model))
    # the pre-projection representation is trained and passes
    model.use_proj = False
    assert set(assert_export_trained(model, x, tracker.trained(model))) == {"body.weight",
                                                                            "body.bias"}


def test_export_path_tracing_leaves_rng_grads_and_batchnorm_alone():
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(5, 5), nn.BatchNorm1d(5), nn.Linear(5, 2))
    model.export_latent = model.forward
    model.train()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    x = (torch.randn(3, 5),)
    rng = torch.get_rng_state()
    stats = model[1].running_mean.clone()
    export_path_parameters(model, x)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(stats, model[1].running_mean)
    assert model.training
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in model.parameters())


def _mae(**kw):
    return HiEndMAE3D(in_shape=SHAPE, patch=4, embed_dim=16, depth=2, heads=2, decoder_dim=8,
                      decoder_depth=1, decoder_heads=2, zdim=5, **kw)


def test_mae_default_readout_is_phase1_and_goes_through_to_latent():
    torch.manual_seed(0)
    model = _mae().eval()
    x = (torch.rand(2, 1, *SHAPE) > 0.8).float()
    with torch.no_grad():
        h = model._embed(x) + model.pos_embed
        for blk in model.enc_blocks:
            h = blk(h)
        old = model.to_latent(model.enc_norm(h).mean(1))     # Phase 1's encode_z
    assert torch.equal(model.encode_z(x), old)
    assert "to_latent.weight" in export_path_parameters(model, (x,))


def test_mae_pooling_switches():
    x = (torch.rand(2, 1, *SHAPE) > 0.8).float()
    n_tokens = (24 // 4) * (28 // 4) * (24 // 4)
    mean = _mae(latent_projection=False)
    flat = _mae(pooling="flatten", latent_projection=False)
    assert mean.encode_z(x).shape == (2, 16) and mean.latent_dim() == 16
    assert flat.encode_z(x).shape == (2, n_tokens * 16) and flat.latent_dim() == n_tokens * 16
    assert "to_latent.weight" not in export_path_parameters(mean, (x,))
    with pytest.raises(ValueError, match="CLS"):
        _mae(pooling="cls", latent_projection=False)
    with pytest.raises(ValueError, match="latent_projection"):
        _mae(pooling="flatten")


# --------------------------------------------------------------------------- #
# 3. Provenance in checkpoints
# --------------------------------------------------------------------------- #
def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_state_commit_and_dirty_flag(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "a.py")
    _git(repo, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "one")   # a throwaway test repo
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True).stdout.strip()
    st = git_state(str(repo))
    assert st["git_commit"] == head and st["git_dirty"] is False and st["git_diff_md5"] is None
    (repo / "untracked.txt").write_text("not counted\n")
    assert git_state(str(repo))["git_dirty"] is False
    (repo / "a.py").write_text("x = 2\n")
    st = git_state(str(repo))
    assert st["git_dirty"] is True and st["git_modified"] == ["a.py"] and st["git_diff_md5"]
    outside = tmp_path / "plain"
    outside.mkdir()
    assert git_state(str(outside))["git_commit"] is None


def test_label_files_record_path_and_md5(tmp_path):
    p = _csv(tmp_path / "y.csv", "id,outcome", [("0001", 1)])
    rec = label_files({"outcome_csv": p, "env_csv": None, "clinical_csv": str(tmp_path / "no.csv")})
    assert rec["outcome_csv"]["md5"] == file_md5(p) and rec["outcome_csv"]["exists"]
    assert "env_csv" not in rec
    assert rec["clinical_csv"] == {"path": str(tmp_path / "no.csv"), "md5": None, "exists": False}


def _check_provenance(ckpt, seed, planned, completed):
    prov = ckpt["provenance"]
    for key in ("git_commit", "git_dirty", "seed", "epochs_planned", "epochs_completed",
                "label_files", "torch"):
        assert key in prov, key
    assert prov["seed"] == seed and ckpt["cfg"]["seed"] == seed
    assert prov["epochs_planned"] == planned and prov["epochs_completed"] == completed
    assert ckpt["trained_params"], "trained parameter list missing"


def test_vae_checkpoints_carry_provenance(tmp_path):
    from neurocausalpfn.train.train_vae import run_vae

    cfg = _small_vae_cfg(tmp_path / "out")
    cfg["seed"] = 7
    model, hist = run_vae(cfg)
    last = torch.load(os.path.join(cfg["out_dir"], "vae_lesion_last.pt"), map_location="cpu",
                      weights_only=False)
    best = torch.load(os.path.join(cfg["out_dir"], "vae_lesion.pt"), map_location="cpu",
                      weights_only=False)
    _check_provenance(last, 7, 2, 2)
    _check_provenance(best, 7, 2, best["epoch"] + 1)
    assert model.checkpoint_provenance["epochs_completed"] == 2
    assert {"enc.fc_mu.weight", "enc.fc_mu.bias"} <= model.trained_parameter_names


@pytest.mark.parametrize("kind", ["contrastive", "mae", "dscm", "dmvae"])
def test_other_trainers_checkpoints_carry_provenance(kind, tmp_path):
    import importlib

    mod = importlib.import_module(f"neurocausalpfn.train.train_{kind}")
    cfg = mod.prototype_config()
    cfg["out_dir"] = str(tmp_path / kind)
    cfg["seed"] = 11
    cfg["data"].update({"resolution": list(SHAPE), "n_synth": 8, "val_frac": 0.25})
    cfg["train"].update({"epochs": 2, "batch_size": 4})
    if kind == "mae":
        cfg["model"].update({"embed_dim": 16, "depth": 1, "decoder_depth": 1, "heads": 2,
                             "decoder_heads": 2, "latent_projection": False})
    else:
        cfg["model"]["channels"] = [8, 16, 32, 64]
    run = getattr(mod, f"run_{kind}")
    run(cfg)
    ckpt = torch.load(os.path.join(cfg["out_dir"], f"{kind}.pt"), map_location="cpu",
                      weights_only=False)
    _check_provenance(ckpt, 11, 2, 2)


# --------------------------------------------------------------------------- #
# 4. Input switches
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("inp,channels", [("disconnectome", 1), ("both", 2)])
def test_mae_and_dscm_input_switch(inp, channels, tmp_path):
    from neurocausalpfn.train import train_dscm, train_mae

    cfg = train_mae.prototype_config()
    cfg["out_dir"] = str(tmp_path / "mae")
    cfg["data"].update({"resolution": list(SHAPE), "n_synth": 8, "input": inp})
    cfg["model"].update({"embed_dim": 16, "depth": 1, "decoder_depth": 1, "heads": 2,
                         "decoder_heads": 2, "latent_projection": False})
    cfg["train"].update({"epochs": 1, "batch_size": 4})
    model, _ = train_mae.run_mae(cfg)
    assert model.in_channels == channels and model.patch_dim == 4 ** 3 * channels

    cfg = train_dscm.prototype_config()
    cfg["out_dir"] = str(tmp_path / "dscm")
    cfg["data"].update({"resolution": list(SHAPE), "n_synth": 8, "input": inp})
    cfg["model"]["channels"] = [8, 16, 32, 64]
    cfg["train"].update({"epochs": 1, "batch_size": 4})
    model, hist = train_dscm.run_dscm(cfg)
    assert model.in_channels == channels and np.isfinite(hist[-1]["total"])


def test_input_switch_defaults_are_phase1(tmp_path):
    from neurocausalpfn.train import train_contrastive, train_dscm, train_mae

    assert train_mae.full_config()["data"]["input"] == "lesion"
    assert train_dscm.full_config()["data"]["input"] == "lesion"
    assert train_contrastive.full_config()["data"]["input"] == "both"
    mae = train_mae.full_config()["model"]
    assert mae["pooling"] == "mean" and mae["latent_projection"] is True
    ds, ch = train_mae.build_mae_dataset({"seed": 0, "data": {"root": None, "n_synth": 2,
                                                              "input": "lesion"}}, SHAPE)
    assert ch == 1 and ds.binarize is True
    cfg = train_contrastive.prototype_config()
    cfg["data"]["input"] = "lesion"
    cfg["out_dir"] = str(tmp_path / "c")
    with pytest.raises(ValueError, match="both"):
        train_contrastive.run_contrastive(cfg)
